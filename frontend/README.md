# QEFA Dashboard (frontend)

Web dashboard for **QEFA**, a quality-aware aggregation method for federated learning, built as a
BEng Software Engineering final year project. It needs the API in [`../backend`](../backend);
see the [main README](../README.md).

## Pages

| Route | Page | What it does |
|---|---|---|
| `/` | Dashboard | Start a training job and follow each method live over WebSocket |
| `/compare` | Comparison | Accuracy, convergence and per-seed charts, plus aggregation explanations |
| `/predict` | MNIST predict | Draw or upload a digit and compare the models, with a noise sweep |
| `/predict/cifar` | CIFAR-10 predict | Upload an image and compare the models |

The methods compared are FedAvg, FedProx, FedAvg + QEFA and FedProx + QEFA.

## Tech stack

React 18, TypeScript, Vite, Tailwind CSS, Recharts, React Router, Axios.

## Getting started

Requires Node.js 18 or later, and the backend running on port 8000.

```bash
npm install
cp .env.example .env     # Windows PowerShell: Copy-Item .env.example .env
npm run dev
```

Open <http://localhost:5173>. Set `VITE_API_URL` in `.env` if the API runs elsewhere.

| Command | Purpose |
|---|---|
| `npm run dev` | Development server |
| `npm run build` | Type-check and production build |
| `npm run preview` | Serve the production build |

## Project structure

```
src/
  api/           API client and request functions
  components/    Layout and shared components
  hooks/         Training WebSocket hook
  pages/         The four pages above
  types/         API types
```

## Author

Rithurson Shanmugaraja

## License

[MIT](../LICENSE)
