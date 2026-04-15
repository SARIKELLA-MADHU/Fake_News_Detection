from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from datetime import datetime

db = SQLAlchemy()

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)
    is_admin = db.Column(db.Boolean, default=False)
    is_disabled = db.Column(db.Boolean, default=False)

class Post(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    text = db.Column(db.Text, nullable=False)
    image = db.Column(db.String(255), nullable=True)
    label = db.Column(db.String(50), nullable=False) # REAL, FAKE, SUSPICIOUS
    analysis_json = db.Column(db.Text, nullable=False) # Store result dict as JSON string
    shared_from_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    root_post_id = db.Column(db.Integer, nullable=True) # Connects reposts to original post id
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    views = db.Column(db.Integer, default=0)
    repost_count = db.Column(db.Integer, default=0)

    # Relationships
    user = db.relationship('User', foreign_keys=[user_id], backref=db.backref('posts', lazy=True))
    shared_from = db.relationship('User', foreign_keys=[shared_from_id])

class Message(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    sender_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    receiver_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    content = db.Column(db.Text, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

    # Relationships
    sender = db.relationship('User', foreign_keys=[sender_id], backref='sent_messages')
    receiver = db.relationship('User', foreign_keys=[receiver_id], backref='received_messages')

class FactCheck(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    post_id = db.Column(db.Integer, db.ForeignKey('post.id'), nullable=False)
    verified = db.Column(db.Boolean)
    sources_json = db.Column(db.Text, nullable=False) # Detailed sources array stored as JSON

    post = db.relationship('Post', backref=db.backref('fact_checks', uselist=False, lazy=True))
