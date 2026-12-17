param([string]$Port = 'COM11')
$CR = [string][char]13
$sp = [System.IO.Ports.SerialPort]::new($Port, 115200, 'None', 8, 'One')
$sp.ReadTimeout = 200
try { $sp.Open() } catch { Write-Host ('Cannot open ' + $Port + ' : ' + $_.Exception.Message); Read-Host 'Press Enter to quit'; exit 1 }
Write-Host ('Connected ' + $Port + ' @115200-8N1. Type English and digits, Enter to send. Ctrl+C to quit.') -ForegroundColor Green
Start-Sleep -Milliseconds 400
Write-Host -NoNewline $sp.ReadExisting()
while ($true) {
    $s = $sp.ReadExisting()
    if ($s) { Write-Host -NoNewline $s }
    if ([Console]::KeyAvailable) {
        Write-Host ''
        $line = Read-Host 'send'
        $sp.Write($line + $CR)
        $end = (Get-Date).AddSeconds(2)
        while ((Get-Date) -lt $end) {
            $t = $sp.ReadExisting()
            if ($t) { Write-Host -NoNewline $t }
            Start-Sleep -Milliseconds 60
        }
    }
    Start-Sleep -Milliseconds 80
}