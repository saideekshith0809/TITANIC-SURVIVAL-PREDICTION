const express = require('express');
const Prediction = require('../models/Prediction');

const router = express.Router();

// GET PREDICTION HISTORY
router.get('/', async (req, res, next) => {
  try {
    const limit = Math.min(100, Math.max(1, parseInt(req.query.limit, 10) || 10));
    const predictions = await Prediction.find()
      .sort({ createdAt: -1 })
      .limit(limit)
      .lean();

    res.json({ predictions });
  } catch (err) {
    next(err);
  }
});

// CREATE A SAVED PREDICTION
router.post('/', async (req, res, next) => {
  try {
    const {
      passengerId,
      passengerName,
      pclass,
      sex,
      age,
      sibsp,
      parch,
      ticket,
      fare,
      cabin,
      embarked,
      classifier,
      survivalProbability,
      predictedSurvived,
    } = req.body;

    if (
      pclass == null ||
      sex == null ||
      age == null ||
      fare == null ||
      embarked == null ||
      survivalProbability == null
    ) {
      return res.status(400).json({ error: 'Missing required prediction fields.' });
    }

    const prediction = await Prediction.create({
      passengerId: passengerId || null,
      passengerName: passengerName || null,
      pclass: parseInt(pclass, 10),
      sex: parseInt(sex, 10),
      age: parseFloat(age),
      sibsp: sibsp ?? 0,
      parch: parch ?? 0,
      ticket: ticket || '',
      fare: parseFloat(fare),
      cabin: cabin || '',
      embarked: parseInt(embarked, 10),
      classifier: classifier || 'rf',
      survivalProbability: parseFloat(survivalProbability),
      predictedSurvived:
        predictedSurvived !== undefined ? Boolean(predictedSurvived) : survivalProbability >= 0.5,
    });

    res.status(201).json({ prediction });
  } catch (err) {
    next(err);
  }
});

// DELETE ALL PREDICTION HISTORY (CLEANUP)
router.delete('/', async (req, res, next) => {
  try {
    await Prediction.deleteMany({});
    res.json({ success: true, message: 'Prediction history cleared.' });
  } catch (err) {
    next(err);
  }
});

module.exports = router;
