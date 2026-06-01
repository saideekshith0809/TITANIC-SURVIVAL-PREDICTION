const mongoose = require('mongoose');

const batchRunSchema = new mongoose.Schema(
  {
    fileName: { type: String, default: 'upload.csv' },
    classifier: { type: String, enum: ['rf', 'lr'], default: 'rf' },
    totalRows: { type: Number, required: true },
    survivors: { type: Number, required: true },
    deaths: { type: Number, required: true },
    survivalRate: { type: Number, required: true },
    classBreakdown: {
      survivors: { type: Map, of: Number, default: {} },
      totals: { type: Map, of: Number, default: {} },
    },
  },
  { timestamps: true }
);

module.exports = mongoose.model('BatchRun', batchRunSchema);
