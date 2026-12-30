const fields = [
  "intent", "category", "issue_type", "urgency", "sentiment",
  "language_mix", "order_id", "product_name", "payment_method", "resolution_requested"
];

const message = document.querySelector("#message");
const analyze = document.querySelector("#analyze");
const result = document.querySelector("#result");
const statusText = document.querySelector("#status");
const metadata = document.querySelector("#metadata");
const ready = document.querySelector("#ready");

document.querySelectorAll("[data-message]").forEach((button) => {
  button.addEventListener("click", () => {
    message.value = button.dataset.message;
  });
});

async function checkReady() {
  try {
    const response = await fetch("/health/ready");
    if (response.ok) {
      ready.textContent = "READY";
      ready.classList.add("ok");
      if (!statusText.dataset.interacted) statusText.textContent = "The pinned BoliDesk model is ready.";
    } else {
      statusText.textContent = "The model is warming up. This can take a minute after sleep.";
    }
  } catch {
    statusText.textContent = "The service is still starting.";
  }
}

function render(payload) {
  result.classList.remove("empty");
  result.replaceChildren(...fields.map((field) => {
    const line = document.createElement("div");
    line.className = "field";
    const label = document.createElement("span");
    label.textContent = field.replaceAll("_", " ");
    const value = document.createElement("strong");
    value.textContent = payload.result[field] ?? "Not supplied";
    line.append(label, value);
    return line;
  }));
  const info = payload.metadata;
  const decoding = info.constrained_decoding ? "GBNF constrained" : "unconstrained";
  metadata.textContent = `${info.release} · ${info.quantization} · ${decoding} · ${info.latency_ms} ms · ${info.request_id}`;
}

analyze.addEventListener("click", async () => {
  statusText.dataset.interacted = "true";
  if (!message.value.trim()) {
    message.focus();
    statusText.textContent = "Enter a support message first.";
    return;
  }
  result.replaceChildren();
  metadata.textContent = "";
  analyze.disabled = true;
  statusText.textContent = "Analyzing and validating the structured output…";
  try {
    const response = await fetch("/v1/analyze", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({message: message.value})
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.message || payload.detail || "Request failed");
    render(payload);
    statusText.textContent = "Strict schema validation passed.";
  } catch (error) {
    statusText.textContent = error.message;
  } finally {
    analyze.disabled = false;
  }
});

checkReady();
setInterval(checkReady, 10000);

