param([string]$NodeIp)

$ErrorActionPreference = "Stop"
$server = Join-Path $PSScriptRoot ".livekit/livekit-server.exe"
if (!(Test-Path -LiteralPath $server -PathType Leaf)) {
    throw "Extract the official Windows LiveKit release to .livekit."
}
if (!$NodeIp) {
    $interfaces = [Net.NetworkInformation.NetworkInterface]::GetAllNetworkInterfaces()
    $local = $interfaces | Where-Object {
        $_.OperationalStatus -eq "Up" -and $_.NetworkInterfaceType -in ("Wireless80211", "Ethernet")
    } | ForEach-Object { $_.GetIPProperties().UnicastAddresses } | Where-Object {
        $_.Address.AddressFamily -eq "InterNetwork" -and
        $_.Address.IPAddressToString -notlike "169.254.*" -and
        $_.Address.IPAddressToString -notlike "198.18.*" -and
        $_.Address.IPAddressToString -notlike "198.19.*"
    } | Select-Object -First 1
    if ($local) { $NodeIp = $local.Address.IPAddressToString }
}
if (!$NodeIp) {
    throw "No active LAN address found. Pass -NodeIp with the active adapter's IPv4 address."
}
Write-Host "LiveKit dev signal on localhost:7880. ICE candidate address: $NodeIp"
& $server --dev --node-ip $NodeIp
exit $LASTEXITCODE
