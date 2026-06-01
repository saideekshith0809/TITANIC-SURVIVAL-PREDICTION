const express = require('express');
const BatchRun = require('../models/BatchRun');

const router = express.Router();

// GET BATCH RUN HISTORY
router.get('/', async (req, res, next) => {
  try {
    const limit = Math.min(50, Math.max(1, parseInt(req.query.limit, 10) || 5));
    const runs = await BatchRun.find().sort({ createdAt: -1 }).limit(limit).lean();
    res.json({ runs });
  } catch (err) {
    next(err);
  }
});

// CREATE BATCH RUN ENTRY
router.post('/', async (req, res, next) => {
  try {
    const { fileName, classifier, totalRows, survivors, deaths, survivalRate, classBreakdown } =
      req.body;

    if (totalRows == null || survivors == null || deaths == null) {
      return res.status(400).json({ error: 'Missing required batch run fields.' });
    }

    const run = await BatchRun.create({
      fileName: fileName || 'upload.csv',
      classifier: classifier || 'rf',
      totalRows,
      survivors,
      deaths,
      survivalRate: survivalRate ?? (totalRows ? (survivors / totalRows) * 100 : 0),
      classBreakdown: classBreakdown || {},
    });

    res.status(201).json({ run });
  } catch (err) {
    next(err);
  }
});

// DELETE ALL BATCH RUNS
router.delete('/', async (req, res, next) => {
  try {
    await BatchRun.deleteMany({});
    res.json({ success: true, message: 'Batch runs cleared.' });
  } catch (err) {
    next(err);
  }
});

module.exports = router;
