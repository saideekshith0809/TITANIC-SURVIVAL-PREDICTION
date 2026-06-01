const mongoose = require('mongoose');

async function connectDatabase(uri) {
  const connectionUri = uri || process.env.MONGODB_URI || 'mongodb://127.0.0.1:27017/titanic_survival';

  mongoose.set('strictQuery', true);

  await mongoose.connect(connectionUri);
  console.log('MongoDB connected:', mongoose.connection.name);
}

module.exports = { connectDatabase };
