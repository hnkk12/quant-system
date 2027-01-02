# Mỗi sáng: chấm sổ giả lập (1-3 phút). Mỗi tuần một lần, hoặc khi thêm -Full: tải lại toàn bộ dữ liệu và dựng trang
# Mua gì, Giá và theo dõi (khoảng 20 phút). Nhật ký ở .local/daily.log
# Từng bước chạy độc lập: một bước lỗi thì các bước sau vẫn chạy, mã thoát báo lỗi ở cuối.
param([switch]$Full)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
New-Item -ItemType Directory -Force "$root\.local" | Out-Null
$env:PYTHONUTF8 = '1'
$log = "$root\.local\daily.log"
$failed = 0
$mark = "$root\.local\full_ok"   # lần tải đầy đủ thành công gần nhất
# Sang quý mới thì luôn tải đủ để bảng Mua gì có giá chốt quý. Lùi 7 giờ vì phiên Mỹ đóng lúc rạng sáng giờ Việt Nam.
function Get-Quarter([datetime]$when) { $w = $when.AddHours(-7); "$($w.Year)-$([math]::Ceiling($w.Month / 3))" }
function Test-FullDue($last, [datetime]$now) {
    if ($null -eq $last) { return $true }
    (($now - $last).TotalDays -gt 6.5) -or ((Get-Quarter $now) -ne (Get-Quarter $last))
}
$last = if (Test-Path $mark) { (Get-Item $mark).LastWriteTime } else { $null }
$old = Test-FullDue $last (Get-Date)
$steps = @('daily')
if ($Full -or $old) { $steps += 'update', 'watchlist' }
foreach ($step in $steps) {
    $start = Get-Date
    "==== $($start.ToString('yyyy-MM-dd HH:mm')) $step" | Out-File $log -Append -Encoding utf8
    cmd /c "`"$root\.venv\Scripts\python.exe`" run.py $step >> `"$log`" 2>&1"
    $code = $LASTEXITCODE
    "---- $step xong sau $([math]::Round(((Get-Date) - $start).TotalSeconds)) giây, mã thoát $code" | Out-File $log -Append -Encoding utf8
    # watchlist trả 2 khi chỉ có cảnh báo dừng, trang vẫn dựng xong
    if ($code -ne 0 -and -not ($step -eq 'watchlist' -and $code -eq 2)) { $failed = 1 }
}
if ($steps.Count -gt 1 -and -not $failed) { Get-Date -Format s | Out-File $mark -Encoding utf8 }
exit $failed