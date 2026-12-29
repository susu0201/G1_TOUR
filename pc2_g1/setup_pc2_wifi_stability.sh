#!/usr/bin/env bash
# One-shot PC2 Wi-Fi stability & fast single-frequency Mesh roam guard (run with sudo on PC2).
#
# What it does:
#   1. Permanently disables Wi-Fi power_save on NetworkManager + current wlan0
#      (eliminates 1-2.5s sleep-induced latency spikes on 1801_5G and 1801).
#   2. Installs a fast, low-jitter roam-guard systemd service (g1-wifi-roam-guard.service):
#      - Checks RSSI every 5s; triggers after 2 consecutive weak readings (10s) <= -70 dBm.
#      - Performs a targeted single-frequency scan (`iw scan freq <cur_freq>`, ~50ms, zero full-band stall)
#        for sibling Mesh APs on the same channel (falls back to full scan only if none found on cur_freq).
#      - Switches whenever a same-SSID AP is at least +6 dB stronger:
#          1) Prefers sub-second `wpa_cli roam <bssid>` and verifies BSSID actually changed.
#          2) Falls back to `nmcli dev wifi connect <ssid> bssid <bssid>` (keeps static IP 192.168.1.50).
#
# Usage on PC2:
#   sudo /home/unitree/g1_tour_guide/pc2_g1/setup_pc2_wifi_stability.sh
set -euo pipefail

if [ "${EUID}" -ne 0 ]; then
  echo "Please run with sudo: sudo $0" >&2
  exit 1
fi

IFACE="${G1_WIFI_IFACE:-wlan0}"
echo "=== 1. Disable Wi-Fi power_save globally & on 1801/1801_5G ==="
mkdir -p /etc/NetworkManager/conf.d
cat > /etc/NetworkManager/conf.d/99-g1-wifi-powersave-off.conf <<'CONF'
[connection]
wifi.powersave = 2
CONF

for con in "1801_5G" "1801"; do
  if nmcli -t -f NAME con show | grep -Fxq "${con}"; then
    nmcli con mod "${con}" 802-11-wireless.powersave 2 || true
    echo "  Configured powersave=2 (off) on connection '${con}'"
  fi
done

iw dev "${IFACE}" set power_save off 2>/dev/null || true
iw dev "${IFACE}" get power_save 2>/dev/null || true

echo "=== 2. Install fast single-freq Mesh roam guard (/usr/local/bin/g1_wifi_roam_guard.sh) ==="
cat > /usr/local/bin/g1_wifi_roam_guard.sh <<'GUARD'
#!/usr/bin/env bash
set -u
IFACE="${G1_WIFI_IFACE:-wlan0}"
CHECK_INTERVAL_S="${G1_WIFI_CHECK_INTERVAL_S:-5}"
WEAK_DBM="${G1_WIFI_WEAK_DBM:--70}"
DEADZONE_5G_DBM="${G1_WIFI_DEADZONE_5G_DBM:--78}"
FALLBACK_24G_SSID="${G1_WIFI_FALLBACK_24G_SSID:-1801}"
PRIMARY_5G_SSID="${G1_WIFI_PRIMARY_5G_SSID:-1801_5G}"
RETURN_5G_DBM="${G1_WIFI_RETURN_5G_DBM:--62}"
GAIN_MIN_DB="${G1_WIFI_GAIN_MIN_DB:-6}"
STREAK_NEED="${G1_WIFI_WEAK_STREAK:-2}"
COOLDOWN_S="${G1_WIFI_ROAM_COOLDOWN_S:-25}"

weak_streak=0
last_roam_ts=0
last_5g_check_ts=0

iw dev "${IFACE}" set power_save off 2>/dev/null || true
echo "[g1_wifi_roam_guard] Started on ${IFACE} (interval=${CHECK_INTERVAL_S}s weak<=${WEAK_DBM}dBm x${STREAK_NEED} gain>=+${GAIN_MIN_DB}dB 2.4g_fallback<=${DEADZONE_5G_DBM}dBm)"

parse_best_ap() {
  local ssid="$1"
  local cur_bssid="$2"
  awk -v ssid="${ssid}" -v cur="${cur_bssid}" '
    /^BSS / {
      if (bssid != "" && s == ssid && sig != "" && bssid != cur) {
        printf "%d %s %s\n", sig, bssid, freq
      }
      bssid = tolower(substr($2, 1, 17))
      s = ""
      sig = ""
      freq = ""
    }
    /^\tfreq: / { freq = int($2) }
    /^\tsignal: / { sig = int($2) }
    /^\tSSID: / { sub(/^\tSSID: /, ""); s = $0 }
    END {
      if (bssid != "" && s == ssid && sig != "" && bssid != cur) {
        printf "%d %s %s\n", sig, bssid, freq
      }
    }
  ' | sort -rn | head -n 1
}

while true; do
  sleep "${CHECK_INTERVAL_S}"
  iw dev "${IFACE}" set power_save off 2>/dev/null || true

  link_out="$(iw dev "${IFACE}" link 2>/dev/null || true)"
  if ! echo "${link_out}" | grep -q "^Connected to "; then
    weak_streak=0
    continue
  fi

  cur_bssid="$(echo "${link_out}" | awk '/^Connected to /{print tolower($3); exit}')"
  cur_ssid="$(echo "${link_out}" | awk '/^\tSSID: /{sub(/^\tSSID: /, ""); print; exit}')"
  cur_dbm="$(echo "${link_out}" | awk '/^\tsignal: /{print int($2); exit}')"
  cur_freq="$(echo "${link_out}" | awk '/^\tfreq: /{print int($2); exit}')"

  if [ -z "${cur_ssid}" ] || [ -z "${cur_dbm}" ]; then
    weak_streak=0
    continue
  fi

  now_ts="$(date +%s)"
  # If currently on 2.4GHz fallback SSID, periodically check whether primary 5GHz is strong again (>= -62 dBm)
  if [ "${cur_ssid}" = "${FALLBACK_24G_SSID}" ] && [ $((now_ts - last_roam_ts)) -ge "${COOLDOWN_S}" ] && [ $((now_ts - last_5g_check_ts)) -ge 30 ]; then
    last_5g_check_ts="${now_ts}"
    if nmcli -t -f NAME con show | grep -Fxq "${PRIMARY_5G_SSID}"; then
      best_5g="$(iw dev "${IFACE}" scan freq 5180 flush 2>/dev/null | parse_best_ap "${PRIMARY_5G_SSID}" "" || true)"
      b5_dbm="$(echo "${best_5g}" | awk '{print $1}')"
      b5_bssid="$(echo "${best_5g}" | awk '{print $2}')"
      if [ -n "${b5_bssid}" ] && [ -n "${b5_dbm}" ] && [ "${b5_dbm}" -ge "${RETURN_5G_DBM}" ]; then
        echo "[g1_wifi_roam_guard] Returning from 2.4G '${cur_ssid}' (${cur_dbm} dBm) -> '${PRIMARY_5G_SSID}' ${b5_bssid} (${b5_dbm} dBm)"
        nmcli con mod "${PRIMARY_5G_SSID}" 802-11-wireless.bssid "${b5_bssid}" >/dev/null 2>&1 || true
        nmcli con up "${PRIMARY_5G_SSID}" >/dev/null 2>&1 || true
        nmcli con mod "${PRIMARY_5G_SSID}" 802-11-wireless.bssid "" >/dev/null 2>&1 || true
        last_roam_ts="$(date +%s)"
        weak_streak=0
        continue
      fi
    fi
  fi

  if [ "${cur_dbm}" -le "${WEAK_DBM}" ]; then
    weak_streak=$((weak_streak + 1))
  else
    weak_streak=0
    continue
  fi

  if [ "${weak_streak}" -lt "${STREAK_NEED}" ]; then
    continue
  fi

  if [ $((now_ts - last_roam_ts)) -lt "${COOLDOWN_S}" ]; then
    continue
  fi

  # Fast targeted single-frequency scan (~50ms on Mesh sharing one channel); fallback to full scan only if empty
  best_line=""
  if [ -n "${cur_freq}" ] && [ "${cur_freq}" -gt 0 ] 2>/dev/null; then
    best_line="$(iw dev "${IFACE}" scan freq "${cur_freq}" flush 2>/dev/null | parse_best_ap "${cur_ssid}" "${cur_bssid}" || true)"
  fi
  if [ -z "${best_line}" ]; then
    best_line="$(iw dev "${IFACE}" scan flush 2>/dev/null | parse_best_ap "${cur_ssid}" "${cur_bssid}" || true)"
  fi

  best_dbm="$(echo "${best_line}" | awk '{print $1}')"
  best_bssid="$(echo "${best_line}" | awk '{print $2}')"
  best_freq="$(echo "${best_line}" | awk '{print $3}')"

  if [ -n "${best_bssid}" ] && [ -n "${best_dbm}" ] && [ "${best_bssid}" != "${cur_bssid}" ]; then
    gain=$((best_dbm - cur_dbm))
    if [ "${gain}" -ge "${GAIN_MIN_DB}" ]; then
      echo "[g1_wifi_roam_guard] Weak RSSI ${cur_dbm} dBm on ${cur_bssid} (freq=${cur_freq}); roaming '${cur_ssid}' -> ${best_bssid} (${best_dbm} dBm, +${gain} dB, freq=${best_freq})"
      switched=0
      # 1) Try sub-second wpa_cli roam and verify BSSID actually changed (rtl8852bu may ignore roam silently)
      if command -v wpa_cli >/dev/null 2>&1; then
        wpa_cli -i "${IFACE}" roam "${best_bssid}" >/dev/null 2>&1 || true
        sleep 2.5
        after_bssid="$(iw dev "${IFACE}" link 2>/dev/null | awk '/^Connected to /{print tolower($3); exit}')"
        if [ "${after_bssid}" = "${best_bssid}" ]; then
          switched=1
          echo "[g1_wifi_roam_guard] wpa_cli roam succeeded -> ${after_bssid}"
        fi
      fi
      # 2) NEVER trigger disruptive nmcli con up (15-22s blackout!) when signal is still usable (> -78 dBm).
      #    Only allow nmcli reconnect when truly inside a dead-zone (<= DEADZONE_5G_DBM).
      if [ "${switched}" -eq 0 ] && [ "${cur_dbm}" -le "${DEADZONE_5G_DBM}" ]; then
        if nmcli con mod "${cur_ssid}" 802-11-wireless.bssid "${best_bssid}" >/dev/null 2>&1 \
           && nmcli con up "${cur_ssid}" >/dev/null 2>&1; then
          nmcli con mod "${cur_ssid}" 802-11-wireless.bssid "" >/dev/null 2>&1 || true
          after_bssid="$(iw dev "${IFACE}" link 2>/dev/null | awk '/^Connected to /{print tolower($3); exit}')"
          echo "[g1_wifi_roam_guard] dead-zone nmcli profile BSSID roam -> ${after_bssid:-unknown}"
        else
          nmcli con mod "${cur_ssid}" 802-11-wireless.bssid "" >/dev/null 2>&1 || true
        fi
      elif [ "${switched}" -eq 0 ]; then
        echo "[g1_wifi_roam_guard] wpa_cli roam did not switch at ${cur_dbm} dBm; keeping live link (skipping disruptive nmcli reconnect)"
      fi
      last_roam_ts="$(date +%s)"
      weak_streak=0
      continue
    fi
  fi

  # Dead-zone 5GHz -> 2.4GHz fallback (e.g. restroom area where ALL 5GHz APs drop <= -78 dBm)
  if [ "${cur_ssid}" = "${PRIMARY_5G_SSID}" ] && [ "${cur_dbm}" -le "${DEADZONE_5G_DBM}" ]; then
    if nmcli -t -f NAME con show | grep -Fxq "${FALLBACK_24G_SSID}"; then
      best_24="$(iw dev "${IFACE}" scan freq 2462 flush 2>/dev/null | parse_best_ap "${FALLBACK_24G_SSID}" "" || true)"
      if [ -z "${best_24}" ]; then
        best_24="$(iw dev "${IFACE}" scan flush 2>/dev/null | parse_best_ap "${FALLBACK_24G_SSID}" "" || true)"
      fi
      b24_dbm="$(echo "${best_24}" | awk '{print $1}')"
      b24_bssid="$(echo "${best_24}" | awk '{print $2}')"
      if [ -n "${b24_bssid}" ] && [ -n "${b24_dbm}" ] && [ $((b24_dbm - cur_dbm)) -ge 8 ]; then
        echo "[g1_wifi_roam_guard] 5G dead-zone (${cur_dbm} dBm on ${cur_bssid}); falling back to 2.4G '${FALLBACK_24G_SSID}' ${b24_bssid} (${b24_dbm} dBm)"
        nmcli con mod "${FALLBACK_24G_SSID}" 802-11-wireless.bssid "${b24_bssid}" >/dev/null 2>&1 || true
        nmcli con up "${FALLBACK_24G_SSID}" >/dev/null 2>&1 || true
        nmcli con mod "${FALLBACK_24G_SSID}" 802-11-wireless.bssid "" >/dev/null 2>&1 || true
        last_roam_ts="$(date +%s)"
        last_5g_check_ts="${last_roam_ts}"
        weak_streak=0
        continue
      fi
    fi
  fi

  echo "[g1_wifi_roam_guard] Weak RSSI ${cur_dbm} dBm on ${cur_bssid}; no better AP found (best sibling=${best_bssid:-none} ${best_dbm:-n/a} dBm)"
  last_roam_ts="${now_ts}"
  weak_streak=0
done
GUARD
chmod +x /usr/local/bin/g1_wifi_roam_guard.sh

cat > /etc/systemd/system/g1-wifi-roam-guard.service <<'UNIT'
[Unit]
Description=Unitree G1 PC2 Wi-Fi PowerSave-Off & Fast Single-Freq Mesh Roam Guard
After=NetworkManager.service network-online.target

[Service]
Type=simple
ExecStart=/usr/local/bin/g1_wifi_roam_guard.sh
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT

systemctl daemon-reload
systemctl enable --now g1-wifi-roam-guard.service
systemctl restart g1-wifi-roam-guard.service
systemctl --no-pager -l status g1-wifi-roam-guard.service | head -n 12 || true

iw dev "${IFACE}" link || true
iw dev "${IFACE}" get power_save || true
echo "[setup_pc2_wifi_stability] Done."
