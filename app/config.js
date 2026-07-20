(() => {
  "use strict";

  const bundle = window.MODEL_DATA;
  if (!bundle?.config) {
    document.body.innerHTML = "<p>設定情報がありません。train_models.pyでモデルを再生成してください。</p>";
    return;
  }

  let currentConfig = structuredClone(bundle.config);
  let apiToken = null;
  let pollTimer = null;
  const form = document.getElementById("configForm");
  const retrainButton = document.getElementById("retrainButton");
  const restoreButton = document.getElementById("restoreButton");
  const progressBar = document.getElementById("progressBar");
  const progressText = document.getElementById("progressText");
  const runtimeBadge = document.getElementById("runtimeBadge");

  function getPath(object, path) {
    return path.split(".").reduce((value, key) => value[key], object);
  }

  function setPath(object, path, value) {
    const keys = path.split(".");
    const leaf = keys.pop();
    const target = keys.reduce((value, key) => value[key], object);
    target[leaf] = value;
  }

  function fillForm(config) {
    document.querySelectorAll("[data-path]").forEach(input => {
      input.value = getPath(config, input.dataset.path);
    });
    document.getElementById("summaryModel").textContent = `3 → ${config.model.hiddenWidth} × ${config.model.residualBlocks} blocks → 2`;
    document.getElementById("summaryActivation").textContent = config.model.activation.toUpperCase();
    document.getElementById("summaryOptimizer").textContent = config.training.optimizer.toUpperCase();
  }

  function readForm() {
    const config = structuredClone(currentConfig);
    document.querySelectorAll("[data-path]").forEach(input => {
      const value = input.tagName === "SELECT" ? input.value : Number(input.value);
      setPath(config, input.dataset.path, value);
    });
    config.gp.plainMultiplier = 1;
    return config;
  }

  function setRuntime(mode, text) {
    runtimeBadge.className = `runtime-badge ${mode}`.trim();
    runtimeBadge.textContent = text;
  }

  async function loadRuntime() {
    try {
      const response = await fetch("/api/config", { cache: "no-store" });
      if (!response.ok) throw new Error("API unavailable");
      const payload = await response.json();
      apiToken = payload.token;
      currentConfig = payload.config;
      fillForm(currentConfig);
      retrainButton.disabled = payload.training.status === "running";
      setRuntime(payload.training.status === "running" ? "busy" : "online", payload.training.status === "running" ? "再学習中" : "LOCAL API ONLINE");
      if (payload.training.status === "running") pollStatus();
    } catch {
      retrainButton.disabled = true;
      setRuntime("", "閲覧モード");
      progressText.textContent = "再学習する場合は serve_app.py から開いてください。";
    }
  }

  async function pollStatus() {
    clearTimeout(pollTimer);
    try {
      const response = await fetch("/api/retrain/status", { cache: "no-store" });
      const status = await response.json();
      const completed = Math.max(0, Number(status.stage) + 1);
      const total = Number(status.totalStages) || 24;
      progressBar.style.width = `${Math.min(100, completed / total * 100)}%`;
      if (status.status === "running") {
        setRuntime("busy", "再学習中");
        progressText.textContent = `ID 0〜${Math.max(0, status.stage)} まで完了 · ${completed}/${total}`;
        pollTimer = setTimeout(pollStatus, 1000);
      } else if (status.status === "complete") {
        setRuntime("online", "完了");
        progressText.textContent = "全モデルを更新しました。グラフページを再読み込みすると反映されます。";
        retrainButton.disabled = false;
        progressBar.style.width = "100%";
      } else if (status.status === "failed") {
        setRuntime("", "学習失敗");
        progressText.textContent = status.message || "再学習に失敗しました。ログを確認してください。";
        retrainButton.disabled = false;
      }
    } catch {
      progressText.textContent = "進捗を取得できません。";
      retrainButton.disabled = false;
    }
  }

  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (!apiToken || retrainButton.disabled) return;
    if (!window.confirm("設定を保存し、24段階×2モードを再学習しますか？")) return;
    retrainButton.disabled = true;
    progressBar.style.width = "0%";
    progressText.textContent = "設定を検証しています…";
    try {
      const response = await fetch("/api/retrain", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Retrain-Token": apiToken },
        body: JSON.stringify(readForm()),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || "再学習を開始できませんでした");
      currentConfig = readForm();
      pollStatus();
    } catch (error) {
      retrainButton.disabled = false;
      setRuntime("", "開始失敗");
      progressText.textContent = error.message;
    }
  });

  restoreButton.addEventListener("click", () => fillForm(currentConfig));
  fillForm(currentConfig);
  loadRuntime();
})();
