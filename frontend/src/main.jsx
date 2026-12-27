import React, { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { api, useData, useLive } from './api';
import { ModelHealth, Performance, Policy } from './metrics';
import { money, number, percent, Stat, State, time } from './ui';
import './style.css';

const nav = [
  ['feed', '≋', 'Live feed'], ['queue', '▤', 'Review queue'], ['performance', '▥', 'Performance'],
  ['policy', '⊞', 'Policy'], ['models', '◇', 'Model health'],
];
const descriptions = {
  feed: 'Watch simulated payments as Vigil scores them.',
  queue: 'Investigate flagged payments in order of expected loss.',
  performance: 'Measure the policy against labeled transactions.',
  policy: 'Compare thresholds against payments scored by the active model.',
  models: 'Inspect the active model and previously loaded versions.',
};
function Brand() {
  return <div className="brand"><span className="brand-icon" aria-hidden="true">V</span><span>Vigil<small>Fraud operations</small></span></div>;
}

function SignIn({ onLogin }) {
  const [status, setStatus] = useState({});
  async function submit(event) {
    event.preventDefault();
    const credentials = Object.fromEntries(new FormData(event.currentTarget));
    setStatus({ busy: true });
    try {
      onLogin(await api('/session', { method: 'POST', body: JSON.stringify(credentials) }));
    } catch (error) {
      setStatus({ error: error.message });
    }
  }
  return <main className="login-shell"><div className="login-card">
    <Brand />
    <h1>Sign in to Vigil</h1>
    <p>Open the fraud operations workspace.</p>
    <form onSubmit={submit}>
      <label>Username<select name="username" autoComplete="username"><option>analyst</option><option>admin</option></select></label>
      <label>Password<input name="password" type="password" autoComplete="current-password" required /></label>
      {status.error && <State error={status.error} />}
      <button className="primary" disabled={status.busy}>{status.busy ? 'Signing in…' : 'Sign in'}</button>
    </form>
  </div></main>;
}

function Decision({ value }) {
  return <span className={`badge ${value}`}>{value}</span>;
}

function Transactions({ rows, onOpen, queue = false, resolved = false }) {
  return <div className="table-scroll"><table>
    <thead><tr><th>Transaction</th><th>{queue ? 'Case type' : 'Scored at'}</th><th>Amount</th><th>Fraud risk</th>
      <th>{resolved ? 'Outcome' : queue ? 'Expected loss' : 'Decision'}</th></tr></thead>
    <tbody>{rows.map(row => {
      const tx = queue ? row.transaction : row;
      return <tr key={tx.id}>
        <td><button className="link" onClick={() => onOpen(tx.id)}>#{tx.id}</button></td>
        <td>{queue ? (row.sampled ? 'Random sample' : 'Policy review') : time(tx.scored_at)}</td>
        <td>{money(tx.amount)}</td>
        <td><span className="risk-cell">{percent(tx.fraud_probability)} <progress value={tx.fraud_probability} max="1" aria-label={`Fraud risk ${percent(tx.fraud_probability)}`} /></span></td>
        <td>{resolved ? <Decision value={row.outcome} /> : queue ? money(row.expected_loss) : <Decision value={tx.decision} />}</td>
      </tr>;
    })}</tbody>
  </table></div>;
}

function Feed({ state, onOpen, openQueue }) {
  const [filter, setFilter] = useState('all');
  const { data, error } = state;
  if (!data) return <State error={error}>Loading transactions…</State>;
  const counts = data.counts;
  const rows = data.items.filter(row => filter === 'all' || row.decision === filter);
  return <>
    <div className="stats">
      <Stat label="Transactions scored" value={number(Object.values(counts).reduce((sum, value) => sum + value, 0))} />
      <Stat label="Approved by policy" value={number(counts.approve || 0)} tone="green" />
      <Stat label="Pending review" value={number(data.pending)} tone="amber" />
      <Stat label="Blocked by policy" value={number(counts.block || 0)} tone="red" />
    </div>
    <section className="panel">
      <div className="panel-header"><div><h2>Recent transactions</h2><p>Latest 50 scores</p></div>
        <div className="toolbar"><select aria-label="Filter by decision" value={filter} onChange={event => setFilter(event.target.value)}>
          <option value="all">All decisions</option><option value="approve">Approved</option><option value="review">Review</option><option value="block">Blocked</option>
        </select><button onClick={openQueue}>Review queue →</button></div></div>
      {rows.length ? <Transactions rows={rows} onOpen={onOpen} /> : <State>{data.items.length ? 'No recent payments match this filter.' : 'Waiting for a scoring client or simulator to send payments.'}</State>}
    </section>
  </>;
}

function Queue({ revision, onOpen }) {
  const [status, setStatus] = useState('pending');
  const [offset, setOffset] = useState(0);
  const size = 25;
  const { data, error } = useData(`/reviews?status=${status}&limit=${size}&offset=${offset}`, revision);
  useEffect(() => {
    if (data && offset && offset >= data.total) setOffset(Math.max(0, Math.floor((data.total - 1) / size) * size));
  }, [data, offset]);
  const tabs = ['pending', 'resolved'];
  return <section className="panel">
    <div className="panel-header"><div><h2>Cases</h2><p>{data ? `${number(data.total)} ${status}` : 'Review activity'}</p></div>
      <div className="toolbar" aria-label="Case status">{tabs.map(tab => <button key={tab} className={tab === status ? 'selected' : ''} aria-pressed={tab === status}
        onClick={() => { setStatus(tab); setOffset(0); }}>{tab}</button>)}</div></div>
    {data?.items.length ? <Transactions rows={data.items} onOpen={onOpen} queue resolved={status === 'resolved'} /> :
      <State error={error}>{data ? `No ${status} cases.` : 'Loading cases…'}</State>}
    {data?.total > size && <div className="pagination">
      <button disabled={!offset} onClick={() => setOffset(offset - size)}>Previous</button>
      <span>{offset + 1}–{Math.min(offset + size, data.total)} of {number(data.total)}</span>
      <button disabled={offset + size >= data.total} onClick={() => setOffset(offset + size)}>Next</button>
    </div>}
  </section>;
}

const fields = { ProductCD: 'Product code', card4: 'Card network', card6: 'Card type', DeviceType: 'Device type',
  DeviceInfo: 'Device', P_emaildomain: 'Purchaser email domain', R_emaildomain: 'Recipient email domain' };

function CaseDetail({ id, revision, refresh, onBack, onOpen }) {
  const { data, error } = useData(`/transactions/${id}`, revision);
  const history = useData(`/transactions/${id}/history`, revision);
  const [note, setNote] = useState('');
  const [action, setAction] = useState({});
  async function resolve(outcome) {
    setAction({ busy: true });
    try {
      await api(`/reviews/${id}/resolve`, { method: 'POST', body: JSON.stringify({ outcome, note: note.trim() || null }) });
      refresh();
      setAction({});
    } catch (failure) {
      if (failure.status === 409) refresh();
      setAction({ error: failure.message });
    }
  }
  const review = data?.review;
  return <>
    <button className="back" onClick={onBack}>← Back to transactions</button>
    {!data ? <State error={error}>Loading transaction…</State> : <>
      <div className="stats">
        <Stat label="Payment amount" value={money(data.amount)} />
        <Stat label="Fraud probability" value={percent(data.fraud_probability)} tone="amber" />
        <Stat label="Automated decision" value={<Decision value={data.decision} />} />
        <Stat label="Prior payments at scoring" value={number(data.card_transactions_last_hour)} />
      </div>
      <div className="detail-grid">
        <section className="panel padded"><h2>Payment details</h2><dl className="facts">
          <dt>Scored at</dt><dd>{time(data.scored_at)}</dd><dt>Model version</dt><dd>{data.model_version}</dd>
          {Object.entries(fields).filter(([key]) => data.raw[key]).map(([key, label]) => <React.Fragment key={key}><dt>{label}</dt><dd>{data.raw[key]}</dd></React.Fragment>)}
        </dl></section>
        <section className="panel padded"><h2>Top risk reasons</h2>
          {data.reasons.length ? <><ul className="reasons">{data.reasons.map(reason => <li key={reason.label}>{reason.label}<strong>+{reason.contribution.toFixed(2)}</strong></li>)}</ul><p>Positive TreeSHAP contributions in raw model log-odds.</p></> : <State>No readable risk contributions were recorded.</State>}
        </section>
      </div>
      {review && <section className="panel padded review-form"><h2>Analyst decision</h2>
        <p>{review.sampled ? 'Random sample' : 'Policy review'} · {money(review.expected_loss)} expected loss</p>
        {action.error && <State error={action.error} />}
        {review.outcome ? <><Decision value={review.outcome} /><p>{review.resolved_by || 'Analyst'} · {time(review.resolved_at)}</p>{review.note && <p className="note">{review.note}</p>}</> : <>
          <label>Notes <span>(optional)</span><textarea maxLength={2000} value={note} onChange={event => setNote(event.target.value)} rows="3" /></label>
          <div className="toolbar"><button disabled={action.busy} onClick={() => resolve('legitimate')}>Approve payment</button><button className="danger" disabled={action.busy} onClick={() => resolve('fraud')}>Block payment</button></div>
        </>}
      </section>}
      <section className="panel"><div className="panel-header"><div><h2>Card history</h2><p>Up to 20 earlier payments from the preceding hour</p></div></div>
        {history.data?.length ? <Transactions rows={history.data} onOpen={onOpen} /> : <State error={history.error}>{history.data ? 'No earlier payments in this window.' : 'Loading history…'}</State>}
      </section>
    </>}
  </>;
}

function Workspace({ user, onLogout }) {
  const live = useLive();
  const [page, setPage] = useState('feed');
  const [id, setId] = useState(null);
  const [error, setError] = useState('');
  const feed = useData('/transactions', live.revision);
  const currentPage = nav.find(item => item[0] === page)[2];
  async function logout() {
    try { await api('/session', { method: 'DELETE' }); onLogout(); }
    catch (failure) { setError(failure.message); }
  }
  return <div className="workspace">
    <aside className="sidebar">
      <Brand />
      <nav aria-label="Workspace">
        <p>Operations</p>
        {nav.slice(0, 3).map(([key, icon, label]) => <button key={key} aria-current={page === key ? 'page' : undefined} onClick={() => { setPage(key); setId(null); }}><i aria-hidden="true">{icon}</i>{label}{key === 'queue' && feed.data?.pending > 0 && <b>{number(feed.data.pending)}</b>}</button>)}
        {user.role === 'admin' && <><p>Administration</p>{nav.slice(3).map(([key, icon, label]) => <button key={key} aria-current={page === key ? 'page' : undefined} onClick={() => { setPage(key); setId(null); }}><i aria-hidden="true">{icon}</i>{label}</button>)}</>}
      </nav>
      <div className="account"><span className="avatar" aria-hidden="true">{user.username[0].toUpperCase()}</span><div><strong>{user.username}</strong><button onClick={logout}>Sign out</button></div></div>
    </aside>
    <main className="main">
      <header className="topbar"><span>Payment monitoring</span><div><span className="simulation">Simulation</span><span className={`connection ${live.connected ? 'online' : ''}`}>{live.connected ? 'Live updates' : 'Polling'}</span></div></header>
      <div className="content">
        <div className="page-title"><h1>{id ? `Transaction #${id}` : currentPage}</h1><p>{id ? 'Scoring evidence and review activity' : descriptions[page]}</p></div>
        {error && <State error={error} />}
        {id ? <CaseDetail key={id} id={id} {...live} onBack={() => setId(null)} onOpen={setId} /> : <>
          {page === 'feed' && <Feed state={feed} onOpen={setId} openQueue={() => setPage('queue')} />}
          {page === 'queue' && <Queue revision={live.revision} onOpen={setId} />}
          {page === 'performance' && <Performance revision={live.revision} />}
          {page === 'policy' && <Policy revision={live.revision} />}
          {page === 'models' && <ModelHealth revision={live.revision} />}
        </>}
      </div>
    </main>
  </div>;
}

function App() {
  const [user, setUser] = useState(undefined);
  const [error, setError] = useState('');
  function session() {
    setError('');
    api('/session').then(setUser).catch(failure => {
      if (failure.status === 401) setUser(null);
      else setError(failure.message);
    });
  }
  useEffect(() => {
    session();
    const expire = () => setUser(null);
    window.addEventListener('vigil:expired', expire);
    return () => window.removeEventListener('vigil:expired', expire);
  }, []);
  if (error) return <main className="login-shell"><div><State error={error} /><button onClick={session}>Retry</button></div></main>;
  if (user === undefined) return <main className="login-shell"><State>Checking session…</State></main>;
  return user ? <Workspace user={user} onLogout={() => setUser(null)} /> : <SignIn onLogin={setUser} />;
}

createRoot(document.getElementById('root')).render(<App />);
