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
GAIN_MIN_DB="${G1_WIFI_GAIN_MIN_DB:-6}"
STREAK_NEED="${G1_WIFI_WEAK_STREAK:-2}"
COOLDOWN_S="${G1_WIFI_ROAM_COOLDOWN_S:-25}"

weak_streak=0
last_roam_ts=0

iw dev "${IFACE}" set power_save off 2>/dev/null || true
echo "[g1_wifi_roam_guard] Started on ${IFACE} (interval=${CHECK_INTERVAL_S}s weak<=${WEAK_DBM}dBm x${STREAK_NEED} gain>=+${GAIN_MIN_DB}dB cooldown=${COOLDOWN_S}s)"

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

  if [ "${cur_dbm}" -le "${WEAK_DBM}" ]; then
    weak_streak=$((weak_streak + 1))
  else
    weak_streak=0
    continue
  fi

  if [ "${weak_streak}" -lt "${STREAK_NEED}" ]; then
    continue
  fi

  now_ts="$(date +%s)"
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
      # 2) Fallback: temporarily pin BSSID on the EXISTING static-IP profile, reconnect, then immediately clear pin
      if [ "${switched}" -eq 0 ]; then
        if nmcli con mod "${cur_ssid}" 802-11-wireless.bssid "${best_bssid}" >/dev/null 2>&1 \
           && nmcli con up "${cur_ssid}" >/dev/null 2>&1; then
          nmcli con mod "${cur_ssid}" 802-11-wireless.bssid "" >/dev/null 2>&1 || true
          after_bssid="$(iw dev "${IFACE}" link 2>/dev/null | awk '/^Connected to /{print tolower($3); exit}')"
          echo "[g1_wifi_roam_guard] nmcli profile BSSID roam -> ${after_bssid:-unknown}"
        else
          nmcli con mod "${cur_ssid}" 802-11-wireless.bssid "" >/dev/null 2>&1 || true
          nmcli con up "${cur_ssid}" >/dev/null 2>&1 || true
          after_bssid="$(iw dev "${IFACE}" link 2>/dev/null | awk '/^Connected to /{print tolower($3); exit}')"
          echo "[g1_wifi_roam_guard] nmcli con up fallback -> ${after_bssid:-unknown}"
        fi
      fi
      last_roam_ts="$(date +%s)"
      weak_streak=0
    else
      echo "[g1_wifi_roam_guard] Weak RSSI ${cur_dbm} dBm on ${cur_bssid}; best sibling ${best_bssid} is only ${best_dbm} dBm (+${gain} dB < +${GAIN_MIN_DB} dB)"
      last_roam_ts="${now_ts}"
      weak_streak=0
    fi
  else
    echo "[g1_wifi_roam_guard] Weak RSSI ${cur_dbm} dBm on ${cur_bssid}; no sibling AP found for '${cur_ssid}'"
    last_roam_ts="${now_ts}"
    weak_streak=0
  fi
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
