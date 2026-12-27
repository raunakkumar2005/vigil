import { useEffect, useState } from 'react';

export async function api(path, options = {}) {
  const response = await fetch(`/api${path}`, {
    ...options,
    headers: options.body ? { 'Content-Type': 'application/json' } : undefined,
  });
  if (response.status === 204) return null;
  const result = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw Object.assign(new Error(typeof result.detail === 'string' ? result.detail : 'The request could not be completed.'), {
      status: response.status,
    });
  }
  return result;
}

export function useData(path, revision = 0, body) {
  const [state, setState] = useState({});
  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    setState(previous => ({ path, data: previous.path === path ? previous.data : undefined }));
    api(path, { signal: controller.signal, ...(body && { method: 'POST', body }) })
      .then(data => setState({ path, data }))
      .catch(error => {
        if (error.name === 'AbortError') return;
        if (error.status === 401) window.dispatchEvent(new Event('vigil:expired'));
        setState({ path, error: error.message });
      });
    return () => controller.abort();
  }, [path, revision, body]);
  return state.path === path ? state : {};
}

export function useLive() {
  const [revision, setRevision] = useState(0);
  const [connected, setConnected] = useState(false);
  const refresh = () => setRevision(value => value + 1);
  useEffect(() => {
    let socket;
    let retry;
    let disposed = false;
    function connect() {
      const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
      socket = new WebSocket(`${protocol}//${location.host}/api/live`);
      socket.onopen = () => setConnected(true);
      socket.onmessage = () => setRevision(value => value + 1);
      socket.onclose = () => {
        if (disposed) return;
        setConnected(false);
        retry = setTimeout(connect, 5000);
      };
    }
    connect();
    return () => {
      disposed = true;
      clearTimeout(retry);
      socket?.close();
    };
  }, []);
  useEffect(() => {
    if (connected) return;
    const timer = setInterval(() => setRevision(value => value + 1), 5000);
    return () => clearInterval(timer);
  }, [connected]);
  return { revision, connected, refresh };
}
