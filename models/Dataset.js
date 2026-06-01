const mongoose = require('mongoose');

const datasetSchema = new mongoose.Schema(
  {
    fileName: { type: String, required: true, trim: true },
    recordCount: { type: Number, required: true },
    isActive: { type: Boolean, default: false },
    uploadedBy: { type: String, default: 'admin' },
  },
  { timestamps: true }
);

module.exports = mongoose.model('Dataset', datasetSchema);
