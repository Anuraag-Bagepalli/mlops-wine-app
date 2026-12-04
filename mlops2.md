**For an empty Ubuntu EC2 server, follow these steps in order.** You’ll install Git and Docker, clone the repository, build the application, and start it.

**1. Configure the EC2 security group**

Allow inbound access:

| Port | Source | Purpose |
|---|---|---|
| 22 | Your public IP | SSH |
| 8000 | Your public IP | Frontend and API |

The instance needs a public IP and internet access.

**2. Connect from your laptop**

In PowerShell:

```powershell
ssh -i "$env:USERPROFILE\Downloads\wine-lab.pem" ubuntu@YOUR_EC2_PUBLIC_IP
```

**Run all remaining commands in the EC2 terminal.**

**3. Install Git and download tools**

```bash
sudo apt update
sudo apt install -y git curl ca-certificates
```

**4. Install Docker**

Add Docker’s verification key:

```bash
sudo install -m 0755 -d /etc/apt/keyrings

sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
  -o /etc/apt/keyrings/docker.asc

sudo chmod a+r /etc/apt/keyrings/docker.asc
```

Add its package repository:

```bash
sudo tee /etc/apt/sources.list.d/docker.sources > /dev/null <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "$VERSION_CODENAME")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF
```

Install and start Docker:

```bash
sudo apt update

sudo apt install -y docker-ce docker-ce-cli containerd.io \
  docker-buildx-plugin docker-compose-plugin

sudo systemctl enable --now docker
```

Verify:

```bash
sudo docker run --rm hello-world
```

**5. Clone the GitHub repository**

```bash
cd ~

git clone https://github.com/Anuraag-Bagepalli/mlops-wine-app.git

cd mlops-wine-app
```

Cloning already downloads the latest code. To check for any subsequent updates:

```bash
git pull --ff-only origin main
```

**6. Check the downloaded files**

```bash
ls -la
ls static
```

Your application files should be:

```text
mlops-wine-app/
├── app.py
├── model.joblib
├── requirements.txt
├── mlops.md
└── static/
    └── index.html
```

**7. Create the Dockerfile**

```bash
cat > Dockerfile <<'EOF'
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py model.joblib ./
COPY static ./static

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
EOF
```

This packages the Python environment, dependencies, trained model, backend, and frontend.

**8. Build the image**

```bash
sudo docker build -t wine-api:1.0 .
```

Wait for the build to finish successfully.

**9. Start the application**

```bash
sudo docker run -d \
  --name wine-api \
  --restart unless-stopped \
  -p 8000:8000 \
  wine-api:1.0
```

**10. Verify it is running**

```bash
sudo docker ps
sudo docker logs wine-api
```

Check health:

```bash
curl -f http://localhost:8000/health
```

Expected:

```json
{"status":"ok","model_loaded":true}
```

**11. Open the frontend**

On your laptop, open:

```text
http://YOUR_EC2_PUBLIC_IP:8000/
```

Click **Predict quality** using the prefilled values. The expected prediction is **5 / 10**.

API documentation is available at:

```text
http://YOUR_EC2_PUBLIC_IP:8000/docs
```

