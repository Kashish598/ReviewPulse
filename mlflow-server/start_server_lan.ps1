param([Parameter(Mandatory=$true)][string]$LanIp)
Set-Location $PSScriptRoot
.\.venv-mlflow\Scripts\Activate.ps1
$env:MLFLOW_FLASK_SERVER_SECRET_KEY = python -c "import secrets; print(secrets.token_hex(32))"
$pw = Read-Host "Admin password (12+ chars)" -AsSecureString
$env:MLFLOW_AUTH_ADMIN_PASSWORD = [System.Net.NetworkCredential]::new("", $pw).Password
$env:MLFLOW_AUTH_CONFIG_PATH = "$PSScriptRoot\basic_auth.ini"
$env:MLFLOW_ENABLE_WORKSPACES = "true"
if ($env:MLFLOW_AUTH_ADMIN_PASSWORD.Length -lt 12) { Write-Host "Password too short or empty, stopping."; return }
$hosts = "localhost,localhost:5000,127.0.0.1,127.0.0.1:5000,$LanIp,${LanIp}:5000"
mlflow server --app-name basic-auth --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow_team.db --serve-artifacts --artifacts-destination D:/MLflow/mlartifacts --enable-workspaces --allowed-hosts $hosts