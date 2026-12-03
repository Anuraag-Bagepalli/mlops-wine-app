Below is the **complete workflow for a fresh deployment**, including the frontend, backend, model, Docker configuration, and testing.

The frontend and API run together at:

```text
http://YOUR_EC2_IP:8000/
```

The request flow is:

```text
Frontend form
     ↓ POST /predict
FastAPI backend
     ↓ model.predict()
Saved scaler + SVM model
     ↓
Predicted quality returned to the frontend
```

**1. Create the EC2 instance**

Use these settings:

| Setting | Value |
|---|---|
| Name | `wine-model-api` |
| Operating system | Ubuntu Server 24.04 LTS |
| Architecture | x86_64 |
| Instance type | `t3.small` |
| Storage | 12 GiB |
| Public IPv4 | Enabled |
| Key pair | Download as `wine-lab.pem` |

Configure these security-group inbound rules:

| Port | Source | Purpose |
|---|---|---|
| 22 | Your public IP | SSH |
| 8000 | Your public IP | Frontend and API |

The instance needs a public subnet with an internet-gateway route.

**2. Connect from your laptop**

In Windows PowerShell:

```powershell
ssh -i "$env:USERPROFILE\Downloads\wine-lab.pem" ubuntu@YOUR_EC2_IP
```

Replace `YOUR_EC2_IP` with the instance’s public IPv4 address.

**All subsequent terminal commands run inside EC2.**

**3. Install download tools**

```bash
sudo apt update
sudo apt install -y ca-certificates curl
```

This refreshes Ubuntu’s package list and installs tools for HTTPS downloads.

**4. Configure Docker’s package repository**

Create the directory for verification keys:

```bash
sudo install -m 0755 -d /etc/apt/keyrings
```

Download Docker’s signing key:

```bash
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
  -o /etc/apt/keyrings/docker.asc

sudo chmod a+r /etc/apt/keyrings/docker.asc
```

Add the repository:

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

Refresh the package list **after adding the repository**:

```bash
sudo apt update
```

If the update stalls on a connection, retry with:

```bash
sudo apt-get \
  -o Acquire::ForceIPv4=true \
  -o Acquire::http::Timeout=20 \
  -o Acquire::https::Timeout=20 update
```

**5. Install and start Docker**

```bash
sudo apt install -y docker-ce docker-ce-cli containerd.io \
  docker-buildx-plugin docker-compose-plugin

sudo systemctl enable --now docker
```

Verify:

```bash
sudo docker run --rm hello-world
```

You should see **“Hello from Docker!”**

**6. Create the project folder**

```bash
mkdir -p ~/wine-api/static
cd ~/wine-api
```

The finished project will look like:

```text
wine-api/
├── app.py
├── model.joblib
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── sample-request.json
└── static/
    └── index.html
```

| File | Purpose |
|---|---|
| `app.py` | Backend API and frontend route |
| `model.joblib` | Downloaded trained pipeline |
| `requirements.txt` | Python dependencies |
| `Dockerfile` | Application packaging instructions |
| `.dockerignore` | Excludes unnecessary files from the build |
| `sample-request.json` | Test measurements |
| `static/index.html` | Frontend form, styling, and JavaScript |

**7. Download the existing trained model**

```bash
curl -fL \
  https://huggingface.co/julien-c/wine-quality/resolve/main/sklearn_model.joblib \
  -o model.joblib
```

Check the downloaded file:

```bash
echo "f163e61594190915171651609102ecf30a4dfa23a140f6d28cfa8f06dbda6952  model.joblib" \
  | sha256sum -c -
```

Expected:

```text
model.joblib: OK
```

If verification fails, stop and investigate the changed artifact.

This file contains the fitted **StandardScaler and SVM classifier**. We are loading the existing trained pipeline, without training it again.

**8. Create `requirements.txt`**

```bash
cat > requirements.txt <<'EOF'
numpy==1.21.6
scipy==1.7.3
scikit-learn==0.24.2
joblib==1.1.1
threadpoolctl==3.1.0
fastapi==0.115.6
pydantic==2.10.4
uvicorn==0.34.0
EOF
```

These versions belong to the **wine application**. The newer packages used in the digit-training Colab notebook are a separate environment.

**9. Create the updated `app.py`**

This version serves both the frontend and prediction API.

```bash
cat > app.py <<'EOF'
from pathlib import Path

import joblib
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field


BASE_DIR = Path(__file__).resolve().parent

# Restore the existing trained pipeline once during startup.
model = joblib.load(BASE_DIR / "model.joblib")

app = FastAPI(
    title="Wine Quality Prediction API",
    description="A pretrained wine-quality classifier with a simple frontend.",
    version="2.0.0",
)


class WineInput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    fixed_acidity: float = Field(ge=0)
    volatile_acidity: float = Field(ge=0)
    citric_acid: float = Field(ge=0)
    residual_sugar: float = Field(ge=0)
    chlorides: float = Field(ge=0)
    free_sulfur_dioxide: float = Field(ge=0)
    total_sulfur_dioxide: float = Field(ge=0)
    density: float = Field(gt=0)
    ph: float = Field(ge=0, le=14)
    sulphates: float = Field(ge=0)
    alcohol: float = Field(ge=0, le=100)


@app.get("/", include_in_schema=False)
def frontend():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}


@app.post("/predict")
def predict(wine: WineInput):
    # Match the input order used during training.
    features = [[
        wine.fixed_acidity,
        wine.volatile_acidity,
        wine.citric_acid,
        wine.residual_sugar,
        wine.chlorides,
        wine.free_sulfur_dioxide,
        wine.total_sulfur_dioxide,
        wine.density,
        wine.ph,
        wine.sulphates,
        wine.alcohol,
    ]]

    # The saved pipeline already handles scaling.
    prediction = model.predict(features)[0]

    return {"predicted_quality": int(prediction)}
EOF
```

**10. Create the frontend**

The page collects the measurements and sends them to `/predict` on the same server.

```bash
cat > static/index.html <<'EOF'
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Wine Quality Predictor</title>

<style>
* {
  box-sizing: border-box;
}

body {
  margin: 0;
  padding: 32px 20px;
  background: #f5f2f5;
  color: #302735;
  font-family: Arial, sans-serif;
}

main {
  max-width: 760px;
  margin: auto;
  padding: 32px;
  background: white;
  border-radius: 16px;
}

h1 {
  margin-top: 0;
  color: #713c56;
}

p {
  line-height: 1.6;
}

.fields {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 18px;
  margin-top: 24px;
}

label {
  display: block;
  font-size: 14px;
  font-weight: bold;
}

input {
  width: 100%;
  margin-top: 8px;
  padding: 11px;
  border: 1px solid #cfc5d1;
  border-radius: 6px;
  font-size: 16px;
}

input:focus-visible,
button:focus-visible,
a:focus-visible {
  outline: 3px solid #b46f92;
  outline-offset: 3px;
}

.actions {
  display: flex;
  gap: 12px;
  margin-top: 24px;
}

button {
  flex: 1;
  padding: 14px;
  border: 0;
  border-radius: 8px;
  background: #713c56;
  color: white;
  font-size: 16px;
  cursor: pointer;
}

button.secondary {
  background: #eee7ef;
  color: #513a59;
}

button:disabled {
  opacity: 0.6;
  cursor: wait;
}

#result {
  margin-top: 24px;
  padding: 20px;
  border-radius: 8px;
  background: #f5f2f5;
  font-size: 20px;
}

#result.error {
  color: #a02038;
}

.note {
  color: #726777;
  font-size: 14px;
}

a {
  color: #713c56;
}

@media (max-width: 520px) {
  main {
    padding: 22px;
  }

  .fields {
    grid-template-columns: 1fr;
  }

  .actions {
    flex-direction: column;
  }
}
</style>
</head>

<body>
<main>
  <h1>Wine Quality Predictor</h1>

  <p>
    Enter a wine sample's chemical measurements.
    The trained model will estimate its quality rating.
  </p>

  <form id="wine-form">
    <div class="fields" id="fields"></div>

    <div class="actions">
      <button type="submit" id="predict-button">
        Predict quality
      </button>

      <button type="button" id="sample-button" class="secondary">
        Load sample
      </button>
    </div>
  </form>

  <div id="result" role="status" aria-live="polite">
    Your prediction will appear here.
  </div>

  <p class="note">
    The result is a predicted rating on the dataset's 0–10 scale.
    This model returns classes 3–8.
    It is an estimate, not a confidence percentage.
  </p>

  <a href="/docs">View API documentation</a>
</main>

<script>
const definitions = [
  ["fixed_acidity", "Fixed acidity (g/dm³)", 7.4, 0],
  ["volatile_acidity", "Volatile acidity (g/dm³)", 0.7, 0],
  ["citric_acid", "Citric acid (g/dm³)", 0, 0],
  ["residual_sugar", "Residual sugar (g/dm³)", 1.9, 0],
  ["chlorides", "Chlorides (g/dm³)", 0.076, 0],
  ["free_sulfur_dioxide", "Free sulfur dioxide (mg/dm³)", 11, 0],
  ["total_sulfur_dioxide", "Total sulfur dioxide (mg/dm³)", 34, 0],
  ["density", "Density (g/cm³)", 0.9978, 0.000001],
  ["ph", "pH", 3.51, 0, 14],
  ["sulphates", "Sulphates (g/dm³)", 0.56, 0],
  ["alcohol", "Alcohol (% vol)", 9.4, 0, 100]
];

const form = document.getElementById("wine-form");
const fields = document.getElementById("fields");
const result = document.getElementById("result");
const predictButton = document.getElementById("predict-button");
const sampleButton = document.getElementById("sample-button");

fields.innerHTML = definitions.map(
  ([name, label, value, min, max]) => `
    <label for="${name}">
      ${label}
      <input
        id="${name}"
        name="${name}"
        type="number"
        step="any"
        min="${min}"
        ${max === undefined ? "" : `max="${max}"`}
        value="${value}"
        required
      >
    </label>
  `
).join("");

function clearResult() {
  result.className = "";
  result.textContent = "Measurements updated. Predict again.";
}

form.addEventListener("input", clearResult);

sampleButton.addEventListener("click", () => {
  definitions.forEach(([name, label, value]) => {
    document.getElementById(name).value = value;
  });
  clearResult();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  if (!form.reportValidity()) {
    return;
  }

  const data = Object.fromEntries(
    definitions.map(([name]) => [
      name,
      Number(document.getElementById(name).value)
    ])
  );

  predictButton.disabled = true;
  sampleButton.disabled = true;
  form.setAttribute("aria-busy", "true");
  result.className = "";
  result.textContent = "Predicting…";

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 20000);

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify(data),
      signal: controller.signal
    });

    const body = await response.json();

    if (!response.ok) {
      const message = Array.isArray(body.detail)
        ? body.detail.map(
            item => `${item.loc.slice(1).join(".")}: ${item.msg}`
          ).join("; ")
        : body.detail || `Request failed: HTTP ${response.status}`;

      throw new Error(message);
    }

    const quality = body.predicted_quality;

    if (!Number.isInteger(quality) || quality < 3 || quality > 8) {
      throw new Error("The server returned an unexpected prediction.");
    }

    result.textContent = `Predicted quality: ${quality} / 10`;

  } catch (error) {
    result.className = "error";
    result.textContent = error.name === "AbortError"
      ? "Request timed out. Check that the API is running."
      : `Could not predict: ${error.message}`;

  } finally {
    clearTimeout(timer);
    predictButton.disabled = false;
    sampleButton.disabled = false;
    form.removeAttribute("aria-busy");
  }
});
</script>
</body>
</html>
EOF
```

**11. Create the Dockerfile**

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

This packages Python, dependencies, frontend, backend, and the model together.

The older Python and ML dependencies reproduce the existing wine model’s environment. This remains a temporary lab setup; a lasting service should use a supported runtime.

**12. Create `.dockerignore`**

```bash
cat > .dockerignore <<'EOF'
.git
__pycache__
*.pyc
.venv
*.pem
*.before-frontend
sample-request.json
EOF
```

This keeps unnecessary files and private keys out of the Docker build context.

**13. Create the test input file**

```bash
cat > sample-request.json <<'EOF'
{
  "fixed_acidity": 7.4,
  "volatile_acidity": 0.7,
  "citric_acid": 0.0,
  "residual_sugar": 1.9,
  "chlorides": 0.076,
  "free_sulfur_dioxide": 11,
  "total_sulfur_dioxide": 34,
  "density": 0.9978,
  "ph": 3.51,
  "sulphates": 0.56,
  "alcohol": 9.4
}
EOF
```

**14. Build the image**

From `~/wine-api`:

```bash
sudo docker build -t wine-api:2.0 .
```

Wait for the build to finish successfully.

The image now contains:

```text
Python
  + installed libraries
  + app.py
  + model.joblib
  + static/index.html
```

**15. Start the service**

For a **fresh server without an existing `wine-api` container**:

```bash
sudo docker run -d \
  --name wine-api \
  --restart unless-stopped \
  -p 8000:8000 \
  wine-api:2.0
```

If you are updating your **existing deployment**, build the image first, then replace the container:

```bash
sudo docker stop wine-api
sudo docker rm wine-api
```

Then run the same `docker run` command above.

Removing the container does not delete the source files in `~/wine-api`.

**16. Check the container**

```bash
sudo docker ps
sudo docker logs wine-api
```

Look for:

```text
Application startup complete.
Uvicorn running on http://0.0.0.0:8000
```

**17. Test health and predictions inside EC2**

Check health:

```bash
curl -f http://localhost:8000/health
```

Expected:

```json
{"status":"ok","model_loaded":true}
```

Test a prediction:

```bash
curl -f http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  --data-binary @sample-request.json
```

Expected for the checked model and sample:

```json
{"predicted_quality":5}
```

Check the frontend route:

```bash
curl -I http://localhost:8000/
```

If this returns `405` because the route accepts GET rather than HEAD, use:

```bash
curl -f -o /dev/null -w '%{http_code}\n' \
  http://localhost:8000/
```

Expected:

```text
200
```

**18. Open the frontend**

On your laptop, open:

```text
http://YOUR_EC2_IP:8000/
```

You should see:

- Eleven measurement fields.
- A **Predict quality** button.
- A **Load sample** button.
- A result area.

Click **Predict quality** with the sample values. The result should be:

```text
Predicted quality: 5 / 10
```

Your other endpoints remain available:

| Address | Purpose |
|---|---|
| `http://YOUR_EC2_IP:8000/` | Frontend |
| `http://YOUR_EC2_IP:8000/docs` | Interactive API documentation |
| `http://YOUR_EC2_IP:8000/health` | Health endpoint |
| `POST http://YOUR_EC2_IP:8000/predict` | Prediction endpoint |

Because the frontend sends requests to the relative address `/predict`, it uses the same server and port automatically.

**19. Manage the application**

View logs:

```bash
sudo docker logs --tail 50 wine-api
```

Follow logs while making requests:

```bash
sudo docker logs -f wine-api
```

Press **Ctrl+C** to stop following logs; the container keeps running.

Restart:

```bash
sudo docker restart wine-api
```

Stop:

```bash
sudo docker stop wine-api
```

Start again:

```bash
sudo docker start wine-api
```

Whenever you change `app.py`, `requirements.txt`, the frontend, or the model, **rebuild the image and recreate the container**. Editing the source folder alone does not update files already copied into the image.
