const express = require('express');
const { spawn } = require('child_process');
const fs = require('fs');
const path = require('path');
const Passenger = require('../models/Passenger');
const Prediction = require('../models/Prediction');
const Dataset = require('../models/Dataset');
const { seedPassengersIfEmpty } = require('../utils/seed');

const router = express.Router();
const LOG_FILE = path.join(__dirname, '..', 'training.log');

let trainingActive = false;

// Helpers to read/write log file
function clearLogs() {
  try {
    fs.writeFileSync(LOG_FILE, `[${new Date().toISOString()}] Initializing training logs...\n`);
  } catch (err) {
    console.error('Failed to write log file:', err);
  }
}

function appendLog(text) {
  try {
    fs.appendFileSync(LOG_FILE, text);
  } catch (err) {
    console.error('Failed to append log:', err);
  }
}

// 1. DATASET MANAGEMENT
// Upload a new dataset
router.post('/upload', async (req, res, next) => {
  try {
    const { passengers, fileName } = req.body;
    if (!passengers || !Array.isArray(passengers) || passengers.length === 0) {
      return res.status(400).json({ error: 'No passenger records provided' });
    }

    // Basic Validation
    const validated = passengers.map((p, idx) => {
      if (!p.name || p.pclass == null || !p.sex || p.survived == null) {
        throw new Error(`Record at index ${idx} is missing required fields (name, pclass, sex, survived)`);
      }
      return {
        passengerId: p.passengerId || (idx + 1),
        name: p.name,
        pclass: parseInt(p.pclass, 10),
        sex: p.sex.toLowerCase(),
        age: p.age != null && !isNaN(p.age) ? parseFloat(p.age) : null,
        sibsp: p.sibsp != null ? parseInt(p.sibsp, 10) : 0,
        parch: p.parch != null ? parseInt(p.parch, 10) : 0,
        ticket: p.ticket || '',
        fare: p.fare != null && !isNaN(p.fare) ? parseFloat(p.fare) : 0,
        cabin: p.cabin || '',
        embarked: p.embarked ? p.embarked.toUpperCase() : 'S',
        survived: parseInt(p.survived, 10),
      };
    });

    // Check duplicates in uploaded list
    const seen = new Set();
    const cleanList = [];
    validated.forEach(p => {
      const key = `${p.name}_${p.age}_${p.ticket}`;
      if (!seen.has(key)) {
        seen.add(key);
        cleanList.push(p);
      }
    });

    // Save Dataset record
    await Dataset.updateMany({}, { isActive: false });
    const datasetMeta = await Dataset.create({
      fileName: fileName || 'custom_upload.csv',
      recordCount: cleanList.length,
      isActive: true,
    });

    // Clear current database passengers and insert cleanList
    await Passenger.deleteMany({});
    const inserted = await Passenger.insertMany(cleanList);

    res.json({
      success: true,
      message: `Successfully uploaded ${inserted.length} passengers (removed ${validated.length - cleanList.length} duplicates).`,
      dataset: datasetMeta,
    });
  } catch (err) {
    res.status(400).json({ error: err.message });
  }
});

// List datasets
router.get('/datasets', async (req, res, next) => {
  try {
    const list = await Dataset.find().sort({ createdAt: -1 }).lean();
    res.json({ datasets: list });
  } catch (err) {
    next(err);
  }
});

// Reset dataset to system defaults
router.post('/reset-dataset', async (req, res, next) => {
  try {
    await Passenger.deleteMany({});
    await Dataset.deleteMany({});
    
    // Seed standard passengers
    const samplePath = path.join(__dirname, '..', 'passengers_sample.json');
    let count = 0;
    if (fs.existsSync(samplePath)) {
      const passengers = JSON.parse(fs.readFileSync(samplePath, 'utf-8'));
      await Passenger.insertMany(passengers);
      count = passengers.length;
    }
    
    await Dataset.create({
      fileName: 'passengers_sample.json',
      recordCount: count,
      isActive: true,
      uploadedBy: 'system'
    });

    res.json({ success: true, message: 'Database reset to default sample dataset.', count });
  } catch (err) {
    next(err);
  }
});

// 2. MODEL TRAINING
// Trigger model training
router.post('/train', async (req, res) => {
  if (trainingActive) {
    return res.status(400).json({ error: 'Training is already in progress.' });
  }

  const config = req.body || {};
  
  // Write configuration arguments to train_config.json so train_model.py can read it
  try {
    fs.writeFileSync(
      path.join(__dirname, '..', 'train_config.json'),
      JSON.stringify(config, null, 2)
    );
    
    // Dump active passengers from database to a file for Python script
    const activePassengers = await Passenger.find().lean();
    fs.writeFileSync(
      path.join(__dirname, '..', 'passengers_train.json'),
      JSON.stringify(activePassengers, null, 2)
    );
  } catch (err) {
    return res.status(500).json({ error: 'Failed to write training config or passengers dump: ' + err.message });
  }

  trainingActive = true;
  clearLogs();
  appendLog(`[${new Date().toISOString()}] Model training process started...\n`);
  appendLog(`[Config] Split ratio: ${config.test_split || 0.2}, CV Folds: ${config.cv_folds || 5}\n`);
  appendLog(`[Config] Models active: Random Forest, Logistic Regression, Decision Tree, SVM\n`);
  appendLog(`Running: py train_model.py\n\n`);

  // Spawn Python retraining script
  const pyProcess = spawn('py', ['train_model.py'], {
    cwd: path.join(__dirname, '..'),
  });

  pyProcess.stdout.on('data', (data) => {
    appendLog(data.toString());
  });

  pyProcess.stderr.on('data', (data) => {
    appendLog(`[ERROR] ${data.toString()}`);
  });

  pyProcess.on('close', (code) => {
    trainingActive = false;
    appendLog(`\n[${new Date().toISOString()}] Training finished with exit code ${code}.\n`);
    console.log(`Training script exited with code ${code}`);
  });

  res.json({ success: true, message: 'Training started in background.' });
});

// Get training status and logs
router.get('/train/status', (req, res) => {
  let logs = '';
  if (fs.existsSync(LOG_FILE)) {
    logs = fs.readFileSync(LOG_FILE, 'utf8');
  }
  res.json({
    active: trainingActive,
    logs: logs,
  });
});

// Stream raw logs
router.get('/logs', (req, res) => {
  let logs = 'No logs available.';
  if (fs.existsSync(LOG_FILE)) {
    logs = fs.readFileSync(LOG_FILE, 'utf8');
  }
  res.send(logs);
});

// 3. BACKUP & RESTORE
// Backup database collections
router.get('/backup', async (req, res, next) => {
  try {
    const [passengers, predictions] = await Promise.all([
      Passenger.find().lean(),
      Prediction.find().lean(),
    ]);

    const backupData = {
      backupDate: new Date().toISOString(),
      passengers,
      predictions,
    };

    res.setHeader('Content-disposition', 'attachment; filename=titanic_db_backup.json');
    res.setHeader('Content-type', 'application/json');
    res.write(JSON.stringify(backupData, null, 2));
    res.end();
  } catch (err) {
    next(err);
  }
});

// Restore database from backup JSON
router.post('/restore', async (req, res, next) => {
  try {
    const { passengers, predictions } = req.body;
    if (!passengers || !Array.isArray(passengers)) {
      return res.status(400).json({ error: 'Invalid backup structure. Missing passengers array.' });
    }

    await Passenger.deleteMany({});
    const restoredPassengers = await Passenger.insertMany(passengers);

    let restoredPredictionsCount = 0;
    if (predictions && Array.isArray(predictions)) {
      await Prediction.deleteMany({});
      if (predictions.length > 0) {
        const restoredPredictions = await Prediction.insertMany(predictions);
        restoredPredictionsCount = restoredPredictions.length;
      }
    }

    // Create a new dataset record for the restore
    await Dataset.updateMany({}, { isActive: false });
    await Dataset.create({
      fileName: 'restored_backup.json',
      recordCount: restoredPassengers.length,
      isActive: true,
      uploadedBy: 'admin'
    });

    res.json({
      success: true,
      message: `Database restored successfully. Restored ${restoredPassengers.length} passengers and ${restoredPredictionsCount} predictions.`,
    });
  } catch (err) {
    next(err);
  }
});

module.exports = router;
