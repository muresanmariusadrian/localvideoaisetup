<#
.SYNOPSIS
    Hardened, hardware-isolated USB-C ingest script for Sony a6700.
    Phase 1: Read-only on camera, atomic copy + SHA-256 verification, smart deduplication,
    power-loss & cable-yank resilience, low-disk-space guard, and orphaned .part cleanup.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File "D:\VideoAIEditingLocal\tools\sony_auto_ingest.ps1" -DryRun
    powershell -ExecutionPolicy Bypass -File "D:\VideoAIEditingLocal\tools\sony_auto_ingest.ps1"
#>
[CmdletBinding()]
param(
    [switch]$DryRun,
    [switch]$IncludeXml,
    [switch]$NoToast,
    [string]$TargetRoot = "D:\SonyCamera",
    [string]$ExpectedSerial = "D0CBE020DAA4",
    [string]$ExpectedFriendlyName = "Sony DSC",
    [int64]$MinFreeSpaceSafetyBytes = 2GB,
    [int]$CopyBufferSizeBytes = 4MB
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# --- Constants ---
$PhotoExtensions = @(".arw", ".jpg", ".jpeg", ".hif", ".heif")
$VideoExtensions = @(".mp4", ".mov")
if ($IncludeXml) {
    $VideoExtensions += ".xml"
}

$ManifestPath = Join-Path $TargetRoot ".ingest_manifest.json"
$ManifestBak  = Join-Path $TargetRoot ".ingest_manifest.json.bak"
$LogPath      = Join-Path $TargetRoot "ingest.log"

# --- Helpers ---
function Write-Log {
    param([string]$Message, [string]$Level = "INFO")
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "[$ts] [$Level] $Message"
    Write-Output $line
    if (-not $DryRun) {
        if (-not (Test-Path $TargetRoot)) {
            New-Item -ItemType Directory -Path $TargetRoot -Force | Out-Null
        }
        Add-Content -Path $LogPath -Value $line -Encoding UTF8
    }
}

function Show-Toast {
    param(
        [string]$Title,
        [string]$Body,
        [ValidateSet("Info", "Warning", "Error")]
        [string]$Kind = "Info"
    )
    if ($NoToast -or $DryRun) { return }
    try {
        Add-Type -AssemblyName System.Windows.Forms
        $notify = New-Object System.Windows.Forms.NotifyIcon
        $notify.Icon = switch ($Kind) {
            "Warning" { [System.Drawing.SystemIcons]::Warning }
            "Error"   { [System.Drawing.SystemIcons]::Error }
            default   { [System.Drawing.SystemIcons]::Information }
        }
        $notify.BalloonTipIcon = switch ($Kind) {
            "Warning" { [System.Windows.Forms.ToolTipIcon]::Warning }
            "Error"   { [System.Windows.Forms.ToolTipIcon]::Error }
            default   { [System.Windows.Forms.ToolTipIcon]::Info }
        }
        $notify.BalloonTipTitle = $Title
        $notify.BalloonTipText = $Body
        $notify.Visible = $true
        $notify.ShowBalloonTip(6000)
        Start-Sleep -Milliseconds 1500
        $notify.Dispose()
    } catch {
        # Ignore notification failures in non-interactive sessions
    }
}

function Find-SonySdDrive {
    param(
        [string]$Serial,
        [string]$FriendlyName,
        [int]$WaitSeconds = 5
    )
    $deadline = (Get-Date).AddSeconds($WaitSeconds)
    do {
        $disks = Get-Disk | Where-Object {
            $_.BusType -eq "USB" -and
            $_.FriendlyName -like "$FriendlyName*" -and
            $_.SerialNumber -eq $Serial -and
            $_.Size -gt 1GB
        }
        foreach ($disk in $disks) {
            $parts = Get-Partition -DiskNumber $disk.Number -ErrorAction SilentlyContinue |
                     Where-Object { $_.DriveLetter }
            foreach ($part in $parts) {
                $root = "$($part.DriveLetter):\"
                $hasDcim   = Test-Path (Join-Path $root "DCIM")
                $hasM4Root = Test-Path (Join-Path $root "PRIVATE\M4ROOT")
                if ($hasDcim -and $hasM4Root) {
                    return [PSCustomObject]@{
                        DriveRoot    = $root
                        DriveLetter  = $part.DriveLetter
                        DiskNumber   = $disk.Number
                        SerialNumber = $disk.SerialNumber
                        SizeGB       = [math]::Round($disk.Size / 1GB, 2)
                    }
                }
            }
        }
        if ((Get-Date) -lt $deadline) {
            Start-Sleep -Milliseconds 600
        }
    } while ((Get-Date) -lt $deadline)

    return $null
}

function Load-Manifest {
    param([string]$Path, [string]$BackupPath)
    foreach ($candidate in @($Path, $BackupPath)) {
        if (Test-Path $candidate) {
            try {
                $raw = Get-Content -Path $candidate -Raw -Encoding UTF8
                if ([string]::IsNullOrWhiteSpace($raw)) { continue }
                $parsed = $raw | ConvertFrom-Json
                if ($candidate -eq $BackupPath) {
                    Write-Log "Recovered manifest from backup: $BackupPath" "WARN"
                }
                if ($parsed -is [System.Array]) { return @($parsed) }
                return @($parsed)
            } catch {
                Write-Log "Warning: Could not parse manifest '$candidate' ($($_.Exception.Message))." "WARN"
            }
        }
    }
    return @()
}

function Save-Manifest {
    param([string]$Path, [string]$BackupPath, [array]$Entries)
    $json = ConvertTo-Json -InputObject @($Entries) -Depth 4
    $tmp  = "$Path.tmp"
    Set-Content -Path $tmp -Value $json -Encoding UTF8
    if (Test-Path $Path) {
        Copy-Item -LiteralPath $Path -Destination $BackupPath -Force -ErrorAction SilentlyContinue
    }
    Move-Item -LiteralPath $tmp -Destination $Path -Force
}

function Remove-OrphanedPartFiles {
    param([string]$RootDir)
    if ($DryRun -or -not (Test-Path $RootDir)) { return }
    $orphans = Get-ChildItem -Path $RootDir -Filter "*.part" -File -Recurse -ErrorAction SilentlyContinue
    foreach ($o in $orphans) {
        try {
            Remove-Item -LiteralPath $o.FullName -Force -ErrorAction Stop
            Write-Log "Cleaned up orphaned partial file from an earlier interrupted transfer: $($o.FullName)" "WARN"
        } catch {
            Write-Log "Could not remove orphaned partial file '$($o.FullName)': $($_.Exception.Message)" "WARN"
        }
    }
}

function Build-ExistingIndex {
    param([string]$RootDir, [array]$ManifestEntries)
    $index = @{}

    # 1. Index from manifest
    foreach ($entry in $ManifestEntries) {
        if ($entry.FileName -and $null -ne $entry.SizeBytes) {
            $key = "$($entry.FileName.ToUpperInvariant())|$($entry.SizeBytes)"
            if (-not $index.ContainsKey($key)) {
                $index[$key] = $entry.Destination
            }
        }
    }

    # 2. Index all existing finalized files in D:\SonyCamera (catches manually copied / renamed folders)
    if (Test-Path $RootDir) {
        $allExisting = Get-ChildItem -Path $RootDir -File -Recurse -ErrorAction SilentlyContinue
        foreach ($f in $allExisting) {
            if ($f.Name -in @(".ingest_manifest.json", ".ingest_manifest.json.bak", ".ingest_manifest.json.tmp", "ingest.log")) { continue }
            if ($f.Extension.ToLowerInvariant() -in @(".part", ".tmp")) { continue }
            $key = "$($f.Name.ToUpperInvariant())|$($f.Length)"
            if (-not $index.ContainsKey($key)) {
                $index[$key] = $f.FullName
            }
        }
    }
    return $index
}

function Copy-AndVerifyBuffered {
    param(
        [string]$SourcePath,
        [string]$TempDestPath,
        [int]$BufferSizeBytes = 4MB
    )

    $buffer = New-Object byte[] $BufferSizeBytes
    $srcStream = $null
    $dstStream = $null
    $verifyStream = $null
    $srcSha = $null
    $dstSha = $null

    try {
        $srcSha = [System.Security.Cryptography.SHA256]::Create()
        $srcStream = [System.IO.FileStream]::new(
            $SourcePath,
            [System.IO.FileMode]::Open,
            [System.IO.FileAccess]::Read,
            [System.IO.FileShare]::Read,
            $BufferSizeBytes,
            [System.IO.FileOptions]::SequentialScan
        )
        $dstStream = [System.IO.FileStream]::new(
            $TempDestPath,
            [System.IO.FileMode]::Create,
            [System.IO.FileAccess]::Write,
            [System.IO.FileShare]::None,
            $BufferSizeBytes
        )

        # Pass 1: Single sequential 4 MB-buffered read from SD card -> write to .part + hash on-the-fly
        while (($bytesRead = $srcStream.Read($buffer, 0, $buffer.Length)) -gt 0) {
            $dstStream.Write($buffer, 0, $bytesRead)
            [void]$srcSha.TransformBlock($buffer, 0, $bytesRead, $null, 0)
        }
        [void]$srcSha.TransformFinalBlock($buffer, 0, 0)
        $srcHash = ([System.BitConverter]::ToString($srcSha.Hash)).Replace("-", "")

        $dstStream.Flush()
        $dstStream.Dispose()
        $dstStream = $null
        $srcStream.Dispose()
        $srcStream = $null

        # Pass 2: Buffered 4 MB sequential read-back of written .part file on local SSD for end-to-end SHA-256 verification
        $dstSha = [System.Security.Cryptography.SHA256]::Create()
        $verifyStream = [System.IO.FileStream]::new(
            $TempDestPath,
            [System.IO.FileMode]::Open,
            [System.IO.FileAccess]::Read,
            [System.IO.FileShare]::Read,
            $BufferSizeBytes,
            [System.IO.FileOptions]::SequentialScan
        )
        while (($bytesRead = $verifyStream.Read($buffer, 0, $buffer.Length)) -gt 0) {
            [void]$dstSha.TransformBlock($buffer, 0, $bytesRead, $null, 0)
        }
        [void]$dstSha.TransformFinalBlock($buffer, 0, 0)
        $dstHash = ([System.BitConverter]::ToString($dstSha.Hash)).Replace("-", "")

        if ($srcHash -ne $dstHash) {
            throw "SHA-256 mismatch! Source=$srcHash Dest=$dstHash"
        }

        return $srcHash
    }
    finally {
        if ($verifyStream) { $verifyStream.Dispose() }
        if ($dstStream)    { $dstStream.Dispose() }
        if ($srcStream)    { $srcStream.Dispose() }
        if ($dstSha)       { $dstSha.Dispose() }
        if ($srcSha)       { $srcSha.Dispose() }
    }
}

# --- Single-instance Mutex ---
$mutexCreated = $false
$mutex = New-Object System.Threading.Mutex($true, "Local\SonyA6700AutoIngestMutex", [ref]$mutexCreated)
if (-not $mutexCreated) {
    Write-Output "Another Sony a6700 ingest instance is already running. Exiting."
    exit 0
}

try {
    $modeLabel = if ($DryRun) { "DRY-RUN" } else { "LIVE-COPY" }
    Write-Log "=== Sony a6700 Auto-Ingest Started ($modeLabel) ==="

    $camera = Find-SonySdDrive -Serial $ExpectedSerial -FriendlyName $ExpectedFriendlyName -WaitSeconds 5
    if (-not $camera) {
        Write-Log "Sony a6700 SD card (Serial=$ExpectedSerial) not found. Exiting safely."
        exit 0
    }

    Write-Log "Detected Sony a6700 SD card on $($camera.DriveRoot) (Disk $($camera.DiskNumber), $($camera.SizeGB) GB, Serial=$($camera.SerialNumber))"

    # Clean up any leftover .part files from a previous sudden power-cut or cable pull
    Remove-OrphanedPartFiles -RootDir $TargetRoot

    # Collect candidate media files (strictly read-only on camera)
    $candidates = New-Object System.Collections.Generic.List[object]

    $dcimPath = Join-Path $camera.DriveRoot "DCIM"
    if (Test-Path $dcimPath) {
        Get-ChildItem -Path $dcimPath -File -Recurse -ErrorAction SilentlyContinue | ForEach-Object {
            if ($PhotoExtensions -contains $_.Extension.ToLowerInvariant()) {
                if ($_.Length -le 0) {
                    Write-Log "Skipping 0-byte photo file on camera: $($_.FullName)" "WARN"
                    return
                }
                $candidates.Add([PSCustomObject]@{
                    Category     = "Foto"
                    FileInfo     = $_
                    RelativePath = $_.FullName.Substring($camera.DriveRoot.Length)
                })
            }
        }
    }

    $clipPath = Join-Path $camera.DriveRoot "PRIVATE\M4ROOT\CLIP"
    if (Test-Path $clipPath) {
        Get-ChildItem -Path $clipPath -File -Recurse -ErrorAction SilentlyContinue | ForEach-Object {
            if ($VideoExtensions -contains $_.Extension.ToLowerInvariant()) {
                if ($_.Length -le 0) {
                    Write-Log "Skipping 0-byte video file on camera: $($_.FullName)" "WARN"
                    return
                }
                $candidates.Add([PSCustomObject]@{
                    Category     = "Video"
                    FileInfo     = $_
                    RelativePath = $_.FullName.Substring($camera.DriveRoot.Length)
                })
            }
        }
    }

    if ($candidates.Count -eq 0) {
        Write-Log "No photo or video files found on $($camera.DriveRoot)."
        exit 0
    }

    # Build deduplication index
    $manifestList  = New-Object System.Collections.ArrayList
    foreach ($m in (Load-Manifest -Path $ManifestPath -BackupPath $ManifestBak)) { [void]$manifestList.Add($m) }
    $existingIndex = Build-ExistingIndex -RootDir $TargetRoot -ManifestEntries $manifestList.ToArray()

    # Filter new vs already-copied files
    $toCopy  = New-Object System.Collections.Generic.List[object]
    $skipped = New-Object System.Collections.Generic.List[object]

    foreach ($item in $candidates) {
        $f   = $item.FileInfo
        $key = "$($f.Name.ToUpperInvariant())|$($f.Length)"
        if ($existingIndex.ContainsKey($key)) {
            $skipped.Add([PSCustomObject]@{
                Item       = $item
                ExistingAt = $existingIndex[$key]
            })
        } else {
            $toCopy.Add($item)
        }
    }

    $newPhotos = @($toCopy | Where-Object { $_.Category -eq "Foto" }).Count
    $newVideos = @($toCopy | Where-Object { $_.Category -eq "Video" }).Count

    Write-Log "Scan complete: $($candidates.Count) total on camera | $($toCopy.Count) NEW ($newPhotos Foto, $newVideos Video) | $($skipped.Count) already backed up (skipped)."

    if ($toCopy.Count -eq 0) {
        Show-Toast -Title "Sony a6700" -Body "All $($candidates.Count) files are already backed up. Nothing new to copy."
        Write-Log "=== Nothing new to copy. Done. ==="
        exit 0
    }

    # Low disk space guardrail on destination drive
    $totalBytesNeeded = [int64]0
    foreach ($item in $toCopy) { $totalBytesNeeded += $item.FileInfo.Length }
    $targetDriveLetter = ([System.IO.Path]::GetPathRoot($TargetRoot)).TrimEnd(":\")
    $targetDrive = Get-PSDrive -Name $targetDriveLetter -ErrorAction Stop
    $freeBytes = [int64]$targetDrive.Free
    if ($freeBytes -lt ($totalBytesNeeded + $MinFreeSpaceSafetyBytes)) {
        $needGB = [math]::Round(($totalBytesNeeded + $MinFreeSpaceSafetyBytes) / 1GB, 2)
        $freeGB = [math]::Round($freeBytes / 1GB, 2)
        $msg = "Insufficient space on ${targetDriveLetter}: ($freeGB GB free, need $needGB GB incl. 2 GB safety margin). Transfer aborted safely."
        Write-Log $msg "ERROR"
        Show-Toast -Title "Sony a6700 - Low Disk Space" -Body $msg -Kind "Error"
        exit 1
    }

    $dateFolder = Get-Date -Format "dd_MM_yyyy"
    $dayRoot    = Join-Path $TargetRoot $dateFolder

    if ($DryRun) {
        Write-Log "--- DRY-RUN PREVIEW (no files will be copied or modified) ---"
        Write-Log "Target date folder: $dayRoot (Free space on ${targetDriveLetter}: $([math]::Round($freeBytes/1GB, 2)) GB)"
        foreach ($item in $toCopy) {
            $f       = $item.FileInfo
            $sizeMB  = [math]::Round($f.Length / 1MB, 2)
            $destDir = Join-Path $dayRoot $item.Category
            $dest    = Join-Path $destDir $f.Name
            Write-Log "  [WOULD COPY] $($item.RelativePath) ($sizeMB MB) -> $dest"
        }
        Write-Log "=== DRY-RUN Complete. ==="
        exit 0
    }

    Show-Toast -Title "Sony a6700 Detected" -Body "Copying $newPhotos photo(s) & $newVideos video(s) to $dateFolder..."

    $copiedCount = 0
    $failedCount = 0
    $disconnectedMidRun = $false

    foreach ($item in $toCopy) {
        # Guard against cable pull or camera battery dying mid-batch
        if (-not (Test-Path -LiteralPath $camera.DriveRoot) -or -not (Test-Path -LiteralPath $item.FileInfo.FullName)) {
            $disconnectedMidRun = $true
            Write-Log "Camera disconnected mid-transfer before $($item.FileInfo.Name). Stopping safely; reconnect to resume remaining files." "WARN"
            break
        }

        $f       = $item.FileInfo
        $destDir = Join-Path $dayRoot $item.Category
        if (-not (Test-Path $destDir)) {
            New-Item -ItemType Directory -Path $destDir -Force | Out-Null
        }

        $destPath = Join-Path $destDir $f.Name
        # Handle rare name collision with different file size in same day folder
        if (Test-Path $destPath) {
            $base = [System.IO.Path]::GetFileNameWithoutExtension($f.Name)
            $ext  = $f.Extension
            $n    = 1
            do {
                $destPath = Join-Path $destDir "${base}_${n}${ext}"
                $n++
            } while (Test-Path $destPath)
        }

        $tmpPath = "$destPath.part"
        $sizeMB  = [math]::Round($f.Length / 1MB, 2)
        Write-Log "Copying $($item.RelativePath) ($sizeMB MB) -> $destPath ..."

        try {
            $sw = [System.Diagnostics.Stopwatch]::StartNew()
            $srcHash = Copy-AndVerifyBuffered -SourcePath $f.FullName -TempDestPath $tmpPath -BufferSizeBytes $CopyBufferSizeBytes
            $sw.Stop()

            Move-Item -LiteralPath $tmpPath -Destination $destPath -Force
            # Preserve original camera capture timestamp
            (Get-Item -LiteralPath $destPath).LastWriteTime = $f.LastWriteTime

            [void]$manifestList.Add([PSCustomObject]@{
                FileName       = $f.Name
                Category       = $item.Category
                SizeBytes      = $f.Length
                Sha256         = $srcHash
                RelativeSource = $item.RelativePath
                Destination    = $destPath
                CameraSerial   = $camera.SerialNumber
                CaptureTime    = $f.LastWriteTime.ToString("o")
                CopiedAt       = (Get-Date).ToString("o")
            })
            Save-Manifest -Path $ManifestPath -BackupPath $ManifestBak -Entries $manifestList.ToArray()

            $copiedCount++
            $elapsedSec = [math]::Max($sw.Elapsed.TotalSeconds, 0.01)
            $speedMBs   = [math]::Round(($f.Length / 1MB) / $elapsedSec, 1)
            $elapsedStr = [math]::Round($elapsedSec, 1)
            Write-Log "  [VERIFIED OK] $($f.Name) (SHA-256 match | ${elapsedStr}s @ ${speedMBs} MB/s)"
        } catch {
            # Always clean up incomplete .part file so no corrupted/partial file ever stays on disk
            if (Test-Path -LiteralPath $tmpPath) {
                Remove-Item -LiteralPath $tmpPath -Force -ErrorAction SilentlyContinue
            }
            $failedCount++
            Write-Log "  [FAILED] $($f.Name): $($_.Exception.Message)" "ERROR"

            if (-not (Test-Path -LiteralPath $camera.DriveRoot)) {
                $disconnectedMidRun = $true
                Write-Log "Camera disconnected during copy of $($f.Name). Partial file removed; reconnect to resume." "WARN"
                break
            }
        }
    }

    if ($disconnectedMidRun) {
        $msg = "Camera disconnected mid-transfer! $copiedCount/$($toCopy.Count) files saved & verified safely. Reconnect to resume."
        Write-Log $msg "WARN"
        Show-Toast -Title "Sony a6700 Interrupted" -Body $msg -Kind "Warning"
    } else {
        $summary = "Copied & verified $copiedCount/$($toCopy.Count) files ($newPhotos Foto, $newVideos Video) to $dateFolder."
        if ($failedCount -gt 0) {
            $summary += " ($failedCount failed - check ingest.log)"
        }
        Write-Log $summary
        $toastKind = if ($failedCount -gt 0) { "Warning" } else { "Info" }
        Show-Toast -Title "Sony a6700 Transfer Complete" -Body $summary -Kind $toastKind
    }
    Write-Log "=== Sony a6700 Auto-Ingest Finished ==="
}
finally {
    if ($mutex) {
        try { $mutex.ReleaseMutex() } catch {}
        $mutex.Dispose()
    }
}
