import type { Config } from 'tailwindcss';
const config: Config = { content: ['./app/**/*.{js,ts,jsx,tsx}', './components/**/*.{js,ts,jsx,tsx}'], theme: { extend: { colors: { ink: '#101828', navy: '#101d35', teal: '#0f9f8f', canvas: '#f5f7fb' }, boxShadow: { soft: '0 8px 30px rgba(16,24,40,.06)' } } }, plugins: [] };
export default config;
