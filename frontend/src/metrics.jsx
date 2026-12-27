import React, { useEffect, useRef, useState } from 'react';
import { useData } from './api';
import { money, number, percent, Stat, State, time } from './ui';

function PrecisionRecall({ points }) {
  const canvas = useRef(null);
  useEffect(() => {
    if (!points) return;
    const element = canvas.current;
    function draw() {
      const width = element.clientWidth;
      const height = element.clientHeight;
      const ratio = window.devicePixelRatio || 1;
      element.width = width * ratio;
      element.height = height * ratio;
      const context = element.getContext('2d');
      context.scale(ratio, ratio);
      const left = 62;
      const top = 18;
      const right = width - 24;
      const bottom = height - 56;
      const x = recall => left + (right - left) * recall;
      const y = precision => bottom - (bottom - top) * precision;
      context.font = '12px system-ui';
      for (let i = 0; i <= 4; i++) {
        const tick = i / 4;
        context.strokeStyle = '#253247';
        context.beginPath();
        context.moveTo(left, y(tick));
        context.lineTo(right, y(tick));
        context.stroke();
        context.fillStyle = '#a4b1c7';
        context.textAlign = 'right';
        context.fillText(`${i * 25}%`, left - 8, y(tick) + 4);
        context.textAlign = 'center';
        context.fillText(`${i * 25}%`, x(tick), bottom + 20);
      }
      context.fillText('Recall', (left + right) / 2, height - 10);
      context.save();
      context.translate(14, height / 2);
      context.rotate(-Math.PI / 2);
      context.fillText('Precision', 0, 0);
      context.restore();
      context.strokeStyle = '#6ca9ff';
      context.lineWidth = 2;
      context.beginPath();
      points.forEach(([recall, precision], index) => {
        if (index === 0) context.moveTo(x(recall), y(precision));
        else context.lineTo(x(recall), y(precision));
      });
      context.stroke();
    }
    const observer = new ResizeObserver(draw);
    observer.observe(element);
    draw();
    return () => observer.disconnect();
  }, [points]);
  return <canvas ref={canvas} role="img" aria-label="Precision–recall curve for labeled replay scores" />;
}

export function Performance({ revision }) {
  const { data, error } = useData('/performance', revision);
  if (!data) return <State error={error}>Loading performance…</State>;
  const metrics = data.replay || data.held_out;
  const caught = metrics?.fraud_caught;
  const savings = metrics ? metrics.approve_all_cost - metrics.total_fraud_cost : null;
  return <>
    <div className="stats">
      <Stat label="Fraud intercepted by policy" value={number(caught)} tone="green" />
      <Stat label="Legitimate payments blocked" value={number(metrics?.false_positives)} tone="red" />
      <Stat label="Savings vs. approving all" value={money(savings)} tone="green" />
      <Stat label="Average precision (PR-AUC)" value={percent(metrics?.pr_auc_average_precision)} />
    </div>
    <section className="panel padded chart"><h2>Precision–recall curve</h2>
      <p>{data.replay ? `Labeled replay · ${number(metrics.rows)} payments · ${time(data.recorded_at)}` : metrics ? `Held-out model evaluation · ${number(metrics.rows)} payments` : 'Labeled simulation results'}</p>
      {metrics?.precision_recall ? <PrecisionRecall points={metrics.precision_recall} /> : <State>A labeled replay with both classes will populate the curve and interception counts.</State>}
      {data.replay && <p>Fraud in the review band counts as intercepted under the cost model’s assumption of perfect review.</p>}
    </section>
  </>;
}

export function Policy({ revision }) {
  const { data, error } = useData('/model');
  if (!data) return <State error={error}>Loading thresholds…</State>;
  return <PolicyControls key={data.version} model={data} revision={revision} />;
}

function PolicyControls({ model, revision }) {
  const [thresholds, setThresholds] = useState(model.thresholds);
  const [body, setBody] = useState(JSON.stringify(model.thresholds));
  useEffect(() => {
    const timer = setTimeout(() => setBody(JSON.stringify(thresholds)), 250);
    return () => clearTimeout(timer);
  }, [thresholds]);
  const { data, error } = useData('/policy/preview', revision, body);
  const total = data ? Object.values(data.counts).reduce((sum, count) => sum + count, 0) : 0;
  return <>
    <section className="panel padded"><h2>Decision thresholds</h2>
      <p>Preview only. Active policy reviews at {percent(model.thresholds.review_at)} and blocks at {percent(model.thresholds.block_at)}.</p>
      <div className="thresholds">
        <label>Review at <output>{percent(thresholds.review_at)}</output><input type="range" min="0" max="1.0000000000000002" step="any" value={thresholds.review_at}
          onChange={event => setThresholds({ ...thresholds, review_at: Math.min(event.target.valueAsNumber, thresholds.block_at) })} /></label>
        <label>Block at <output>{percent(thresholds.block_at)}</output><input type="range" min="0" max="1.0000000000000002" step="any" value={thresholds.block_at}
          onChange={event => setThresholds({ ...thresholds, block_at: Math.max(event.target.valueAsNumber, thresholds.review_at) })} /></label>
      </div>
      <button onClick={() => setThresholds(model.thresholds)}>Reset to active thresholds</button>
    </section>
    {data && total > 0 ? <div className="stats">
      <Stat label="Expected policy cost" value={money(data.expected_cost)} />
      <Stat label="Expected cost if all approved" value={money(data.approve_all_cost)} />
      <Stat label="Sent to review by policy" value={`${number(data.counts.review)} / ${number(total)}`} tone="amber" />
      <Stat label="Blocked by policy" value={number(data.counts.block)} tone="red" />
    </div> : <State error={error}>{data ? 'Score payments with the active model to preview cost and workload.' : 'Calculating expected cost…'}</State>}
    {data && total > 0 && <p className="policy-note">Costs assume {money(data.assumptions.review_cost)} per policy review and {money(data.assumptions.legitimate_block_cost)} for each legitimate payment blocked. Review workload excludes random sampling.</p>}
  </>;
}

export function ModelHealth({ revision }) {
  const active = useData('/model', revision);
  const versions = useData('/models', revision);
  if (!active.data) return <State error={active.error}>Loading model…</State>;
  const model = active.data;
  const metrics = model.metrics.test_winner;
  return <>
    <div className="stats">
      <Stat label="Active model" value={model.model_family} />
      <Stat label="Version" value={model.version} />
      <Stat label="Held-out calibration error" value={percent(metrics?.ece_15_bins)} />
      <Stat label="Held-out recall at 1% FPR" value={percent(metrics?.recall_at_1pct_fpr)} />
    </div>
    <section className="panel"><div className="panel-header"><h2>Model versions</h2></div>
      {versions.data ? <div className="table-scroll"><table><thead><tr><th>Version</th><th>Family</th><th>First loaded</th><th>Status</th></tr></thead>
        <tbody>{versions.data.map(row => <tr key={row.version}><td>{row.version}</td><td>{row.model_family}</td><td>{time(row.first_loaded_at)}</td><td>{row.version === model.version ? 'Active' : 'Previously loaded'}</td></tr>)}</tbody>
      </table></div> : <State error={versions.error}>Loading versions…</State>}
    </section>
  </>;
}
