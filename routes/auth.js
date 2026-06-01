const express = require('express');
const User = require('../models/User');

const router = express.Router();

// Simple admin session helper (mock token validation)
router.post('/login', async (req, res, next) => {
  try {
    const { username, password } = req.body;
    if (!username || !password) {
      return res.status(400).json({ error: 'Username and password are required' });
    }

    // Direct check for admin/admin or lookup in DB
    let user = await User.findOne({ username });
    if (!user) {
      // If DB is empty, auto-create the default admin
      const count = await User.countDocuments();
      if (count === 0 && username === 'admin' && password === 'admin') {
        user = await User.create({ username: 'admin', password: 'admin', role: 'admin' });
      } else {
        return res.status(401).json({ error: 'Invalid username or password' });
      }
    }

    if (user.password !== password) {
      return res.status(401).json({ error: 'Invalid username or password' });
    }

    // Success response with token (simulated)
    res.json({
      success: true,
      token: 'mock-jwt-token-for-admin',
      user: {
        id: user._id,
        username: user.username,
        role: user.role
      }
    });
  } catch (err) {
    next(err);
  }
});

router.post('/logout', (req, res) => {
  res.json({ success: true, message: 'Logged out successfully' });
});

router.get('/users', async (req, res, next) => {
  try {
    const users = await User.find().select('-password').sort({ createdAt: -1 }).lean();
    res.json({ users });
  } catch (err) {
    next(err);
  }
});

router.post('/users', async (req, res, next) => {
  try {
    const { username, password, role } = req.body;
    if (!username || !password) {
      return res.status(400).json({ error: 'Username and password are required' });
    }
    const exists = await User.findOne({ username });
    if (exists) return res.status(409).json({ error: 'Username already exists' });
    const user = await User.create({ username, password, role: role || 'admin' });
    res.status(201).json({ user: { id: user._id, username: user.username, role: user.role } });
  } catch (err) {
    next(err);
  }
});

router.delete('/users/:id', async (req, res, next) => {
  try {
    const deleted = await User.findByIdAndDelete(req.params.id);
    if (!deleted) return res.status(404).json({ error: 'User not found' });
    res.json({ success: true });
  } catch (err) {
    next(err);
  }
});

module.exports = router;
