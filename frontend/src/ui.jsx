import React from 'react';

export const number = value => value == null ? '—' : new Intl.NumberFormat().format(value);
export const money = value => value == null ? '—' : new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' }).format(value);
export const percent = value => value == null ? '—' : `${(value * 100).toFixed(2)}%`;
export const time = value => value ? new Date(value).toLocaleString() : '—';

export function State({ error, children }) {
  return <p className={`state ${error ? 'error' : ''}`} role={error ? 'alert' : 'status'}>{error || children}</p>;
}

export function Stat({ label, value, tone }) {
  return <div className={`stat ${tone || ''}`}><span>{label}</span><strong>{value}</strong></div>;
}
