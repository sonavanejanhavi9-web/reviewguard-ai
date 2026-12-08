export const API = (process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000').replace(/\/$/, '');
export function token() { if (typeof window === 'undefined') return ''; return localStorage.getItem('reviewguard_token') || ''; }
export async function api(path: string, options: RequestInit = {}) {
  const headers = new Headers(options.headers || {}); const t = token(); if (t) headers.set('Authorization', `Bearer ${t}`);
  if (options.body && !(options.body instanceof FormData) && !headers.has('Content-Type')) headers.set('Content-Type', 'application/json');
  const response = await fetch(`${API}${path}`, { ...options, headers });
  const data = await response.json().catch(() => ({})); if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`); return data;
}
export function storeAuth(data: any) { localStorage.setItem('reviewguard_token', data.access_token); localStorage.setItem('reviewguard_email', data.user?.email || ''); }
