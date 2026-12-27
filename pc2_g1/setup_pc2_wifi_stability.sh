#!/usr/bin/env bash
# One-shot PC2 Wi-Fi stability & anti-sticky-weak-AP setup (run with sudo on PC2).
#
# What it does:
#   1. Permanently disables Wi-Fi power_save on NetworkManager + current wlan0
#      (eliminates 1-2.5s sleep-induced latency spikes on 1801_5G and 1801).
#   2. Installs a lightweight roam-guard systemd service (g1-wifi-roam-guard.service)
#      that ONLY acts when wlan0 stays < -76 dBm for 3 consecutive checks (45s) AND
#      a same-SSID AP at least 10 dB stronger is available (e.g., roaming back from
#      remote corridor AP to 1801 main AP without dropping static IP 192.168.1.50).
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

echo "=== 2. Install anti-sticky-weak-AP roam guard (/usr/local/bin/g1_wifi_roam_guard.sh) ==="
cat > /usr/local/bin/g1_wifi_roam_guard.sh <<'GUARD'
#!/usr/bin/env bash
set -u
IFACE="${G1_WIFI_IFACE:-wlan0}"
WEAK_DBM="${G1_WIFI_WEAK_DBM:--76}"
GAIN_MIN_DB="${G1_WIFI_GAIN_MIN_DB:-10}"
STREAK_NEED="${G1_WIFI_WEAK_STREAK:-3}"
COOLDOWN_S="${G1_WIFI_ROAM_COOLDOWN_S:-60}"

weak_streak=0
last_roam_ts=0

# Ensure power_save stays off on boot/reconnect
iw dev "${IFACE}" set power_save off 2>/dev/null || true

while true; do
  sleep 15
  iw dev "${IFACE}" set power_save off 2>/dev/null || true

  link_out="$(iw dev "${IFACE}" link 2>/dev/null || true)"
  if ! echo "${link_out}" | grep -q "^Connected to "; then
    weak_streak=0
    continue
  fi

  cur_bssid="$(echo "${link_out}" | awk '/^Connected to /{print tolower($3); exit}')"
  cur_ssid="$(echo "${link_out}" | awk '/^\tSSID: /{sub(/^\tSSID: /, ""); print; exit}')"
  cur_dbm="$(echo "${link_out}" | awk '/^\tsignal: /{print int($2); exit}')"

  if [ -z "${cur_ssid}" ] || [ -z "${cur_dbm}" ]; then
    weak_streak=0
    continue
  fi

  if [ "${cur_dbm}" -lt "${WEAK_DBM}" ]; then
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

  # Scan for a strictly stronger AP of the exact same SSID using iw scan
  best_line="$(iw dev "${IFACE}" scan 2>/dev/null | awk -v ssid="${cur_ssid}" '
    /^BSS / {
      if (bssid != "" && s == ssid && sig != "") {
        printf "%d %s\n", sig, bssid
      }
      bssid = tolower(substr($2, 1, 17))
      s = ""
      sig = ""
    }
    /^\tsignal: / { sig = int($2) }
    /^\tSSID: / { sub(/^\tSSID: /, ""); s = $0 }
    END {
      if (bssid != "" && s == ssid && sig != "") {
        printf "%d %s\n", sig, bssid
      }
    }
  ' | sort -rn | head -n 1 || true)"

  best_dbm="$(echo "${best_line}" | awk '{print $1}')"
  best_bssid="$(echo "${best_line}" | awk '{print $2}')"

  if [ -n "${best_bssid}" ] && [ -n "${best_dbm}" ] && [ "${best_bssid}" != "${cur_bssid}" ]; then
    gain=$((best_dbm - cur_dbm))
    if [ "${gain}" -ge "${GAIN_MIN_DB}" ]; then
      echo "[g1_wifi_roam_guard] Roaming '${cur_ssid}' from ${cur_bssid} (${cur_dbm} dBm) -> ${best_bssid} (${best_dbm} dBm, +${gain} dB)"
      # Prefer fast wpa_cli roam (sub-second, keeps DHCP/static IP); fallback to nmcli con up
      if command -v wpa_cli >/dev/null 2>&1 && wpa_cli -i "${IFACE}" roam "${best_bssid}" >/dev/null 2>&1; then
        :
      else
        nmcli con up "${cur_ssid}" >/dev/null 2>&1 || true
      fi
      last_roam_ts="${now_ts}"
      weak_streak=0
    fi
  fi
done
GUARD
chmod +x /usr/local/bin/g1_wifi_roam_guard.sh

cat > /etc/systemd/system/g1-wifi-roam-guard.service <<'UNIT'
[Unit]
Description=Unitree G1 PC2 Wi-Fi PowerSave-Off & Anti-Sticky-Weak-AP Roam Guard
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
systemctl --no-pager -l status g1-wifi-roam-guard.service | head -n 12 || true

echo "=== 3. Reconnect active Wi-Fi now so powersave=off and strongest AP take effect ==="
active_con="$(nmcli -t -f NAME,DEVICE con show --active | awk -F: -v d="${IFACE}" '$2==d{print $1; exit}')"
if [ -n "${active_con}" ]; then
  echo "  Re-activating '${active_con}' on ${IFACE}..."
  nmcli con up "${active_con}" || true
fi
sleep 2
iw dev "${IFACE}" link || true
iw dev "${IFACE}" get power_save || true
echo "[setup_pc2_wifi_stability] Done."
