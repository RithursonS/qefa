/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        base:    '#0f172a',
        card:    '#1e293b',
        border:  '#334155',
        fedavg:  '#3b82f6',
        fedprox: '#f97316',
        qefa:    '#22c55e',
      },
    },
  },
  plugins: [],
}

