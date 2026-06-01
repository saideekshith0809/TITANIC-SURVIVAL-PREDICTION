require('dotenv').config();

const express = require('express');
const path = require('path');
const cors = require('cors');
const { connectDatabase } = require('./config/database');
const { seedPassengersIfEmpty } = require('./utils/seed');

const passengersRouter = require('./routes/passengers');
const predictionsRouter = require('./routes/predictions');
const batchRouter = require('./routes/batch');
const authRouter = require('./routes/auth');
const adminRouter = require('./routes/admin');

const app = express();
const PORT = process.env.PORT || 3000;

app.use(cors());
app.use(express.json({ limit: '2mb' }));

app.get('/api/health', (req, res) => {
  res.json({ status: 'ok', database: 'mongodb' });
});

app.use('/api/passengers', passengersRouter);
app.use('/api/predictions', predictionsRouter);
app.use('/api/batch', batchRouter);
app.use('/api/auth', authRouter);
app.use('/api/admin', adminRouter);

app.use(express.static(__dirname));

app.use((req, res, next) => {
  if (req.path.startsWith('/api')) {
    return res.status(404).json({ error: 'API route not found' });
  }
  next();
});

app.use((err, req, res, next) => {
  console.error(err);
  res.status(err.status || 500).json({
    error: err.message || 'Internal server error',
  });
});

async function start() {
  // Try to connect to the database, but don't crash the whole app if Mongo isn't available.
  let dbConnected = false;
  try {
    await connectDatabase();
    dbConnected = true;
  } catch (err) {
    console.warn('Warning: Could not connect to MongoDB:', err.message);
    console.warn('Continuing without database. Some API endpoints may be limited.');
  }

  try {
    if (dbConnected) {
      await seedPassengersIfEmpty();
    } else {
      console.log('Skipping DB seeding because database is not connected.');
    }

    app.listen(PORT, () => {
      console.log('\n==================================================');
      console.log('🚢 Titanic Survival Prediction Dashboard');
      console.log(`🌐 App:     http://localhost:${PORT}/`);
      console.log(`📡 API:     http://localhost:${PORT}/api/health`);
      console.log(`🍃 MongoDB: ${process.env.MONGODB_URI || 'mongodb://127.0.0.1:27017/titanic_survival'}`);
      console.log('==================================================\n');
    });
  } catch (err) {
    console.error('Failed to start server:', err.message);
    process.exit(1);
  }
}

start();
