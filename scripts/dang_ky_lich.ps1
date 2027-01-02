# Đăng ký với Windows Task Scheduler: 07:15 sáng thứ Ba tới thứ Bảy (giờ Việt Nam: phiên Mỹ đã đóng, nến ngày crypto vừa chốt lúc 07:00).
# Máy tắt lúc 07:15 thì chạy bù khi mở máy. Ưu tiên thấp, chạy cả khi dùng pin. Gỡ: .\scripts\dang_ky_lich.ps1 -Remove
param([switch]$Remove)
$name = 'quant_finance daily'
if ($Remove) { Unregister-ScheduledTask -TaskName $name -Confirm:$false; "Đã gỡ lịch."; exit }
$script = Join-Path $PSScriptRoot 'daily.ps1'
$action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$script`""
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Tuesday,Wednesday,Thursday,Friday,Saturday -At 7:15am
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -Priority 8 -ExecutionTimeLimit (New-TimeSpan -Hours 1)
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
"Đã đăng ký: 07:15 thứ Ba tới thứ Bảy."
