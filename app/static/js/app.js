(() => {
  const navButtons = document.querySelectorAll(".nav-item");
  const sections = document.querySelectorAll(".view-section");
  const pageTitle = document.getElementById("page-title");

  const titles = {
    overview: "Overview Dashboard",
    analysis: "Order Risk Analysis",
    predict: "Single-Order Predictor",
    orders: "Scored Orders Queue",
    performance: "Model Performance",
  };

  function switchSection(target) {
    navButtons.forEach((b) => b.classList.toggle("active", b.dataset.section === target));
    sections.forEach((s) => s.classList.toggle("active", s.id === `section-${target}`));
    pageTitle.textContent = titles[target] || "Kestrel Home";
  }

  navButtons.forEach((btn) => {
    btn.addEventListener("click", () => switchSection(btn.dataset.section));
  });

  function badgeClass(level) {
    if (level === "High") return "badge badge-high";
    if (level === "Medium") return "badge badge-medium";
    return "badge badge-low";
  }

  function barColor(level) {
    if (level === "High") return "#b91c1c";
    if (level === "Medium") return "#d97706";
    return "#15803d";
  }

  function formatPct(val) {
    return `${(Number(val) * 100).toFixed(1)}%`;
  }

  function formatInr(val) {
    return `₹${Number(val).toLocaleString("en-IN", { maximumFractionDigits: 0 })}`;
  }

  function renderHorizontalBars(containerId, items) {
    const el = document.getElementById(containerId);
    if (!items || !items.length) {
      el.innerHTML = `<div class="empty-state">No data available yet.</div>`;
      return;
    }
    const maxVal = Math.max(...items.map((i) => i.value), 1e-6);
    el.innerHTML = items
      .map((item) => {
        const widthPct = Math.max(2, (item.value / maxVal) * 100);
        return `
          <div class="bar-row">
            <span title="${item.label}">${item.label}</span>
            <div class="bar-track">
              <div class="bar-fill" style="width:${widthPct.toFixed(1)}%"></div>
            </div>
            <strong>${item.display}</strong>
          </div>
        `;
      })
      .join("");
  }

  async function checkHealth() {
    const pill = document.getElementById("api-health-pill");
    const txt = document.getElementById("api-health-text");
    const modelBadge = document.getElementById("active-model-badge");
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      pill.classList.remove("healthy", "degraded");
      pill.classList.add(data.model_loaded ? "healthy" : "degraded");
      txt.textContent = data.model_loaded ? "API Healthy (Model Ready)" : "API Degraded (No Model)";
      modelBadge.textContent = data.model_name ? `Model: ${data.model_name}` : "Model: Not Loaded";
    } catch {
      pill.classList.add("degraded");
      txt.textContent = "API Unreachable";
    }
  }

  async function loadCatalog() {
    const select = document.getElementById("predict-sku-select");
    const orderValInput = document.getElementById("predict-order-value");
    try {
      const res = await fetch("/api/catalog");
      if (!res.ok) return;
      const data = await res.json();
      const products = data.products || [];
      select.innerHTML = products
        .map((p) => `<option value="${p.sku}" data-price="${p.list_price_inr}">${p.sku} — ${p.model_name} (₹${p.list_price_inr})</option>`)
        .join("");
      select.addEventListener("change", () => {
        const opt = select.options[select.selectedIndex];
        if (opt && opt.dataset.price) {
          orderValInput.value = opt.dataset.price;
        }
      });
    } catch {
      // Ignore if catalog endpoint unavailable
    }
  }

  async function loadOverview() {
    const res = await fetch("/api/dashboard/overview");
    const data = await res.json();
    const banner = document.getElementById("pending-banner");
    if (!data.ready) {
      banner.classList.remove("hidden");
      return;
    }
    banner.classList.add("hidden");

    const total = data.total_orders_analysed || 0;
    const rc = data.risk_counts || { High: 0, Medium: 0, Low: 0 };
    document.getElementById("kpi-total-orders").textContent = total.toLocaleString("en-IN");
    document.getElementById("kpi-high-orders").textContent = rc.High.toLocaleString("en-IN");
    document.getElementById("kpi-medium-orders").textContent = rc.Medium.toLocaleString("en-IN");
    document.getElementById("kpi-low-orders").textContent = rc.Low.toLocaleString("en-IN");

    const hist = data.score_histogram || { labels: [], counts: [] };
    renderHorizontalBars(
      "chart-risk-dist",
      hist.labels.map((lbl, idx) => ({
        label: lbl,
        value: hist.counts[idx],
        display: `${hist.counts[idx]}`,
      }))
    );

    const trend = data.monthly_trend || [];
    renderHorizontalBars(
      "chart-monthly-trend",
      trend.map((m) => ({
        label: `${m.month} (${m.orders})`,
        value: m.return_rate,
        display: formatPct(m.return_rate),
      }))
    );

    const m05 = data.model_summary?.validation_metrics_0_5 || {};
    const mOpt = data.model_summary?.validation_metrics_optimal || {};
    document.getElementById("overview-model-kpis").innerHTML = [
      { label: "ROC-AUC", val: Number(m05.roc_auc || 0).toFixed(3) },
      { label: "PR-AUC", val: Number(m05.pr_auc || 0).toFixed(3) },
      { label: "F1 (Optimal)", val: Number(mOpt.f1_score || 0).toFixed(3) },
      { label: "Precision (Opt)", val: formatPct(mOpt.precision || 0) },
      { label: "Recall (Opt)", val: formatPct(mOpt.recall || 0) },
      { label: "Brier Score", val: Number(m05.brier_score || 0).toFixed(4) },
    ]
      .map((k) => `<div class="mini-metric"><div class="label">${k.label}</div><div class="val">${k.val}</div></div>`)
      .join("");

    const finRows = data.financial_summary?.strategies || [];
    const tbody = document.querySelector("#overview-financial-table tbody");
    tbody.innerHTML = finRows
      .map(
        (s) => `
        <tr>
          <td>${s.name}</td>
          <td>${s.orders_called}</td>
          <td>${s.orders_held}</td>
          <td><strong>${formatInr(s.estimated_net_savings_inr)}</strong></td>
        </tr>
      `
      )
      .join("");

    const breakdowns = data.segment_breakdowns || {};
    const segConfig = [
      { key: "payment_mode", title: "By Payment Mode" },
      { key: "shield_member", title: "By Kestrel Shield Status" },
      { key: "family", title: "By Product Family" },
      { key: "sales_channel", title: "By Sales Channel" },
    ];
    const insightsEl = document.getElementById("overview-segment-insights");
    if (insightsEl) {
      insightsEl.innerHTML = segConfig
        .map(({ key, title }) => {
          const items = breakdowns[key] || [];
          const maxRate = Math.max(...items.map((x) => x.return_rate), 0.01);
          const bars = items
            .map((item) => {
              const w = Math.max(4, (item.return_rate / maxRate) * 100);
              return `
                <div class="bar-row">
                  <span title="${item.label} (${item.orders} orders)">${item.label}</span>
                  <div class="bar-track"><div class="bar-fill" style="width:${w.toFixed(1)}%"></div></div>
                  <strong>${formatPct(item.return_rate)}</strong>
                </div>
              `;
            })
            .join("");
          return `<div class="insight-group"><h3>${title}</h3>${bars}</div>`;
        })
        .join("");
    }
  }

  async function loadOrdersTable() {
    const q = document.getElementById("orders-search").value;
    const riskLevel = document.getElementById("orders-risk-filter").value;
    const sortBy = document.getElementById("orders-sort-by").value;
    const sortDir = document.getElementById("orders-sort-dir").value;

    const params = new URLSearchParams({
      q,
      risk_level: riskLevel,
      sort_by: sortBy,
      sort_dir: sortDir,
      limit: "100",
    });

    const res = await fetch(`/api/orders?${params.toString()}`);
    const data = await res.json();
    const tbody = document.querySelector("#orders-table tbody");
    const caption = document.getElementById("orders-count-caption");

    if (!data.ready) {
      caption.textContent = "Awaiting scored orders";
      tbody.innerHTML = `<tr><td colspan="7" class="empty-state">No scored orders available yet.</td></tr>`;
      return;
    }

    caption.textContent = `Showing ${data.orders.length} of ${data.total} orders`;
    tbody.innerHTML = data.orders
      .map(
        (o) => `
        <tr class="clickable-row" data-order-id="${o.order_id}">
          <td><strong>${o.order_id}</strong></td>
          <td>${o.sku} (${o.product_family})</td>
          <td>${o.sales_channel} / ${o.payment_mode}</td>
          <td>${formatInr(o.order_value_inr)}</td>
          <td><strong>${formatPct(o.risk_score)}</strong></td>
          <td><span class="${badgeClass(o.risk_level)}">${o.risk_level}</span></td>
          <td>${o.recommended_action}</td>
        </tr>
      `
      )
      .join("");

    tbody.querySelectorAll("tr.clickable-row").forEach((tr) => {
      tr.addEventListener("click", () => {
        switchSection("analysis");
        inspectOrderById(tr.dataset.orderId);
      });
    });

    // Populate quick-pick sample chips for Order Risk Analysis
    const chipsEl = document.getElementById("quick-order-chips");
    if (chipsEl && !chipsEl.dataset.loaded && data.orders.length > 0) {
      chipsEl.dataset.loaded = "true";
      chipsEl.innerHTML = data.orders
        .slice(0, 5)
        .map((o) => `<button type="button" class="chip" data-oid="${o.order_id}">${o.order_id} (${formatPct(o.risk_score)})</button>`)
        .join("");
      chipsEl.querySelectorAll(".chip").forEach((c) => {
        c.addEventListener("click", () => inspectOrderById(c.dataset.oid));
      });
    }
  }

  async function inspectOrderById(orderId) {
    const errEl = document.getElementById("order-analysis-error");
    const resEl = document.getElementById("order-analysis-result");
    document.getElementById("order-search-input").value = orderId;
    errEl.classList.add("hidden");

    const res = await fetch(`/api/orders/${encodeURIComponent(orderId)}`);
    const data = await res.json();
    if (!res.ok) {
      resEl.classList.add("hidden");
      errEl.textContent = data.detail || "Order not found.";
      errEl.classList.remove("hidden");
      return;
    }

    const o = data.order;
    document.getElementById("detail-order-id").textContent = `Order ${o.order_id}`;
    const badge = document.getElementById("detail-risk-badge");
    badge.className = badgeClass(o.risk_level);
    badge.textContent = `${o.risk_level} Risk`;

    document.getElementById("detail-prob-pct").textContent = formatPct(o.risk_score);
    const bar = document.getElementById("detail-prob-bar");
    bar.style.width = `${(o.risk_score * 100).toFixed(1)}%`;
    bar.style.background = barColor(o.risk_level);

    document.getElementById("detail-action-box").textContent = `Recommended Action: ${o.recommended_action}`;
    document.getElementById("detail-order-kv").innerHTML = `
      <dt>SKU / Family</dt><dd>${o.sku} (${o.product_family})</dd>
      <dt>Order Value</dt><dd>${formatInr(o.order_value_inr)} (Qty: ${o.qty}, Disc: ${o.discount_pct}%)</dd>
      <dt>Channel / Payment</dt><dd>${o.sales_channel} / ${o.payment_mode}</dd>
      <dt>Shield VIP</dt><dd>${o.shield_member ? "Yes (Protected)" : "No"}</dd>
      <dt>Prior Orders / Returns</dt><dd>${o.customer_prior_orders} / ${o.customer_prior_returns}</dd>
      <dt>Default Pincode 000000</dt><dd>${o.is_default_pincode ? "Yes (Walk-in)" : "No"}</dd>
    `;

    const reasonsList = document.getElementById("detail-reasons-list");
    reasonsList.innerHTML = (o.top_reasons || [])
      .map(
        (r) => `
        <li>
          <span>${r.reason}</span>
          <span class="badge ${r.impact === "increases_risk" ? "badge-high" : "badge-low"}">
            ${r.impact === "increases_risk" ? "+" : ""}${Number(r.contribution).toFixed(3)}
          </span>
        </li>
      `
      )
      .join("");

    resEl.classList.remove("hidden");
  }

  async function loadModelPerformance() {
    const res = await fetch("/api/model-performance");
    const data = await res.json();
    if (!data.ready) return;

    const ev = data.evaluation;
    const mOpt = ev.selected_validation_metrics_at_optimal_f1;
    const m05 = ev.selected_validation_metrics_at_0_5;
    const split = ev.split_metadata;

    document.getElementById("perf-split-meta").textContent =
      `Train: ${split.train_rows} orders (${split.train_start.slice(0, 10)} → ${split.train_end.slice(0, 10)}) | Val: ${split.val_rows} orders (${split.val_start.slice(0, 10)} → ${split.val_end.slice(0, 10)})`;

    document.getElementById("perf-metrics-grid").innerHTML = [
      { label: "ROC-AUC", val: m05.roc_auc.toFixed(4) },
      { label: "PR-AUC", val: m05.pr_auc.toFixed(4) },
      { label: "Accuracy (0.5)", val: formatPct(m05.accuracy) },
      { label: "Precision (Opt)", val: formatPct(mOpt.precision) },
      { label: "Recall (Opt)", val: formatPct(mOpt.recall) },
      { label: "F1-Score (Opt)", val: mOpt.f1_score.toFixed(4) },
      { label: "FPR (Opt)", val: formatPct(mOpt.fpr) },
      { label: "FNR (Opt)", val: formatPct(mOpt.fnr) },
      { label: "ECE Calibration", val: m05.ece.toFixed(4) },
    ]
      .map((k) => `<div class="mini-metric"><div class="label">${k.label}</div><div class="val">${k.val}</div></div>`)
      .join("");

    const cm = mOpt.confusion_matrix;
    document.getElementById("perf-cm-caption").textContent = `Threshold: ${mOpt.threshold}`;
    document.getElementById("perf-confusion-matrix").innerHTML = `
      <div class="cm-cell"><div class="cm-num">${cm.tn}</div><div class="cm-lbl">True Negatives (Good Dispatched)</div></div>
      <div class="cm-cell"><div class="cm-num">${cm.fp}</div><div class="cm-lbl">False Positives (Good Flagged)</div></div>
      <div class="cm-cell"><div class="cm-num">${cm.fn}</div><div class="cm-lbl">False Negatives (Missed Returns)</div></div>
      <div class="cm-cell"><div class="cm-num">${cm.tp}</div><div class="cm-lbl">True Positives (Caught Returns)</div></div>
    `;

    const compBody = document.querySelector("#perf-comparison-table tbody");
    compBody.innerHTML = Object.entries(ev.model_comparison || {})
      .map(([name, info]) => {
        const a = info.metrics_at_0_5;
        const b = info.metrics_at_optimal_f1;
        const isWinner = name === ev.selected_model;
        return `
          <tr>
            <td><strong>${name}</strong> ${isWinner ? '<span class="badge badge-low">Selected</span>' : ""}</td>
            <td>${a.roc_auc.toFixed(4)}</td>
            <td>${a.pr_auc.toFixed(4)}</td>
            <td>${formatPct(a.accuracy)}</td>
            <td>${formatPct(b.precision)}</td>
            <td>${formatPct(b.recall)}</td>
            <td>${b.f1_score.toFixed(4)}</td>
            <td>${a.brier_score.toFixed(4)}</td>
          </tr>
        `;
      })
      .join("");

    renderHorizontalBars(
      "perf-top-features",
      (ev.top_features_validation || []).slice(0, 10).map((f) => ({
        label: f.feature.split("__").pop(),
        value: f.importance,
        display: `${(f.importance * 100).toFixed(1)}%`,
      }))
    );

    const errTbody = document.querySelector("#perf-error-table tbody");
    if (errTbody) {
      const segs = ev.error_analysis?.segments || {};
      const selectedRows = [
        ...(segs.payment_mode || []),
        ...(segs.shield_member || []),
        ...(segs.sales_channel || []),
      ];
      errTbody.innerHTML = selectedRows
        .map(
          (r) => `
          <tr>
            <td>${r.segment}</td>
            <td>${r.orders}</td>
            <td>${formatPct(r.actual_return_rate)}</td>
            <td>${formatPct(r.mean_pred_prob)}</td>
            <td>${r.fp_count}</td>
            <td>${r.fn_count}</td>
          </tr>
        `
        )
        .join("");
    }
  }

  document.getElementById("order-search-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const oid = document.getElementById("order-search-input").value.trim();
    if (oid) inspectOrderById(oid);
  });

  ["orders-search", "orders-risk-filter", "orders-sort-by", "orders-sort-dir"].forEach((id) => {
    document.getElementById(id).addEventListener("input", loadOrdersTable);
    document.getElementById(id).addEventListener("change", loadOrdersTable);
  });

  document.getElementById("predict-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const form = e.target;
    const submitBtn = document.getElementById("predict-submit-btn");
    const errEl = document.getElementById("predict-error");
    const resEl = document.getElementById("predict-result");
    const placeholder = document.getElementById("predict-placeholder");
    errEl.classList.add("hidden");
    submitBtn.disabled = true;
    submitBtn.textContent = "Scoring Order...";

    const fd = new FormData(form);
    const payload = {
      order_id: fd.get("order_id"),
      order_placed_at: fd.get("order_placed_at"),
      customer_id: fd.get("customer_id"),
      sku: fd.get("sku"),
      sales_channel: fd.get("sales_channel"),
      payment_mode: fd.get("payment_mode"),
      discount_pct: Number(fd.get("discount_pct")),
      qty: Number(fd.get("qty")),
      order_value_inr: Number(fd.get("order_value_inr")),
      promised_delivery_days: Number(fd.get("promised_delivery_days")),
      delivery_pincode: fd.get("delivery_pincode"),
      is_gift: fd.get("is_gift"),
      customer_prior_orders: Number(fd.get("customer_prior_orders")),
      customer_prior_returns: Number(fd.get("customer_prior_returns")),
      shield_member: fd.get("shield_member"),
      source: fd.get("source"),
      delivery_note: fd.get("delivery_note"),
    };

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        resEl.classList.add("hidden");
        placeholder.classList.add("hidden");
        const detail = data.details ? data.details.map((d) => `${d.field}: ${d.message}`).join("; ") : data.detail || "Prediction failed";
        errEl.textContent = detail;
        errEl.classList.remove("hidden");
        return;
      }

      placeholder.classList.add("hidden");
      document.getElementById("pred-order-id").textContent = data.order_id;
      const badge = document.getElementById("pred-risk-badge");
      badge.className = badgeClass(data.risk_classification);
      badge.textContent = `${data.risk_classification} Risk`;

      document.getElementById("pred-prob-pct").textContent = formatPct(data.return_probability);
      const bar = document.getElementById("pred-prob-bar");
      bar.style.width = `${(data.return_probability * 100).toFixed(1)}%`;
      bar.style.background = barColor(data.risk_classification);

      document.getElementById("pred-action-box").textContent = `Recommended Action: ${data.recommended_employee_action}`;
      document.getElementById("pred-reasons-list").innerHTML = (data.main_prediction_reasons || [])
        .map(
          (r) => `
          <li>
            <span>${r.reason}</span>
            <span class="badge ${r.impact === "increases_risk" ? "badge-high" : "badge-low"}">
              ${r.impact === "increases_risk" ? "+" : ""}${Number(r.contribution).toFixed(3)}
            </span>
          </li>
        `
        )
        .join("");
      document.getElementById("pred-meta-footnote").textContent =
        `Model: ${data.model_name} | Shield VIP: ${data.shield_member ? "Yes" : "No"} | Call >= ${formatPct(data.thresholds_used.medium_risk_call)}, Hold >= ${formatPct(data.thresholds_used.high_risk_hold)}`;

      resEl.classList.remove("hidden");
    } catch (err) {
      errEl.textContent = `Network error calling /api/predict: ${err.message}`;
      errEl.classList.remove("hidden");
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Run Risk Prediction";
    }
  });

  // Initial bootstrap
  checkHealth();
  loadCatalog();
  loadOverview();
  loadOrdersTable();
  loadModelPerformance();
})();
