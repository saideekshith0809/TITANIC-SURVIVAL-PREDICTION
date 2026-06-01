# Titanic Survival Prediction System

Full-stack machine learning application: **Express + MongoDB** backend, **client-side inference** for 4 models + ensemble, interactive dashboard, Model Lab, Reports, and Admin portal.

See [FEATURES.md](FEATURES.md) for the complete feature checklist (all implemented).

## Prerequisites

- [Node.js](https://nodejs.org/) 18+
- [MongoDB](https://www.mongodb.com/try/download/community) running locally (or a MongoDB Atlas connection string)

## Setup

```bash
npm install
cp .env.example .env
```

Edit `.env` if needed:

```
PORT=3000
MONGODB_URI=mongodb://127.0.0.1:27017/titanic_survival
```

## Run

```bash
npm start
```

Open [http://localhost:3000](http://localhost:3000)

On first start, passenger data from `passengers_sample.json` is seeded into MongoDB automatically.

## API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| GET | `/api/health` | Server health check |
| GET | `/api/passengers` | Paginated passenger list (query: `page`, `limit`, `search`, `pclass`, `sex`, `survived`) |
| GET | `/api/passengers/stats` | Dashboard KPI stats |
| GET | `/api/predictions` | Recent saved predictions |
| POST | `/api/predictions` | Save a prediction |
| GET | `/api/batch` | Recent batch runs |
| POST | `/api/batch` | Save a batch run |

## Scripts

- `npm start` — start the server
- `npm run dev` — start with file watch (Node 18+)
- `npm run seed` — re-seed passengers into MongoDB
