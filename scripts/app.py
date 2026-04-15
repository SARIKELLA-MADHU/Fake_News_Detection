from flask import Flask, request, render_template, redirect, url_for, flash
import os
from flask import send_from_directory
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import json

from models import db, User, Post, Message, FactCheck
from backend_core import create_post, share_post, find_source, get_spread_tree

app = Flask(__name__)
app.config['SECRET_KEY'] = 'fake_news_secret'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
db.init_app(app)

login_manager = LoginManager()
login_manager.login_view = 'login'
login_manager.init_app(app)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# -------- GLOBAL FIXED ADMIN CREDENTIALS --------
ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "admin"
# ----------------------------------------------

with app.app_context():
    db.create_all()
    # Ensure ONLY ONE admin exists, using the fixed credentials above.
    if not User.query.filter_by(username=ADMIN_USERNAME).first():
        admin = User(username=ADMIN_USERNAME, password=generate_password_hash(ADMIN_PASSWORD), is_admin=True)
        db.session.add(admin)
        db.session.commit()

# -------- AUTH --------
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            if user.is_disabled:
                flash("Your account is disabled.", "danger")
                return redirect(url_for('login'))
            login_user(user)
            return redirect(url_for('home'))
        else:
            flash("Invalid credentials", "danger")
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        if User.query.filter_by(username=username).first():
            flash("Username already exists", "danger")
            return redirect(url_for('signup'))
        new_user = User(username=username, password=generate_password_hash(password))
        db.session.add(new_user)
        db.session.commit()
        login_user(new_user)
        return redirect(url_for('home'))
    return render_template('signup.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

# -------- HOME --------
@app.route('/')
@login_required
def home():
    posts = Post.query.order_by(Post.timestamp.desc()).all()
    for p in posts:
        p.views += 1
    db.session.commit()
    
    return render_template("index.html", posts=posts, json=json)

# -------- CREATE POST --------
@app.route('/post', methods=['POST'])
@login_required
def post():	
    text = request.form.get('text')
    file = request.files.get('image')

    os.makedirs("temp", exist_ok=True)
    filename = None
    if file and file.filename:
        filename = file.filename
        path = os.path.join("temp", filename)
        file.save(path)

    create_post(user_id=current_user.id, text=text, img_path=filename)
    return redirect('/')

# -------- SHARE POST --------
@app.route('/share', methods=['POST'])
@login_required
def share():
    post_id = int(request.form.get('post_id'))
    share_post(post_id, current_user.id, current_user.id)
    return redirect('/')

# -------- ADMIN --------
@app.route('/admin')
@login_required
def admin_dash():
    if not current_user.is_admin:
        return "Unauthorized", 403
    fake_posts = Post.query.filter_by(label="FAKE").all()
    suspicious_posts = Post.query.filter_by(label="SUSPICIOUS").all()
    users = User.query.all()
    return render_template("admin.html", fake_posts=fake_posts, suspicious_posts=suspicious_posts, users=users, json=json)

@app.route('/admin/delete_post/<int:post_id>')
@login_required
def admin_delete_post(post_id):
    if not current_user.is_admin: return "Unauthorized", 403
    post = Post.query.get(post_id)
    if post:
        FactCheck.query.filter_by(post_id=post.id).delete()
        db.session.delete(post)
        db.session.commit()
    return redirect(url_for('admin_dash'))

@app.route('/admin/mark_post/<int:post_id>/<string:label>')
@login_required
def admin_mark_post(post_id, label):
    if not current_user.is_admin: return "Unauthorized", 403
    post = Post.query.get(post_id)
    if post and label in ['REAL', 'FAKE']:
        post.label = label
        
        # Optionally update the json to reflect admin manual override
        res = json.loads(post.analysis_json)
        res['reason'] = "Manually marked as " + label + " by Admin"
        res['result'] = label
        post.analysis_json = json.dumps(res)
        
        db.session.commit()
    return redirect(url_for('admin_dash'))

@app.route('/admin/disable_user/<int:user_id>')
@login_required
def admin_disable_user(user_id):
    if not current_user.is_admin: return "Unauthorized", 403
    user = User.query.get(user_id)
    if user:
        user.is_disabled = not user.is_disabled
        db.session.commit()
    return redirect(url_for('admin_dash'))

# -------- CHAT --------
@app.route('/chat')
@login_required
def chat():
    users = User.query.filter(User.id != current_user.id).all()
    return render_template("chat.html", users=users)

@app.route('/chat/<int:user_id>', methods=['GET', 'POST'])
@login_required
def chat_with(user_id):
    other_user = User.query.get_or_404(user_id)
    if request.method == 'POST':
        content = request.form.get('content')
        if content:
            msg = Message(sender_id=current_user.id, receiver_id=user_id, content=content)
            db.session.add(msg)
            db.session.commit()
            return redirect(url_for('chat_with', user_id=user_id))
    
    messages = Message.query.filter(
        ((Message.sender_id == current_user.id) & (Message.receiver_id == user_id)) | 
        ((Message.sender_id == user_id) & (Message.receiver_id == current_user.id))
    ).order_by(Message.timestamp).all()
    
    users = User.query.filter(User.id != current_user.id).all()
    return render_template("chat.html", users=users, other_user=other_user, messages=messages)

# -------- SPREAD / SOURCE --------
@app.route('/source')
def source():
    post_id = int(request.args.get('post_id'))
    return find_source(post_id)

@app.route('/graph')
def graph():
    post_id = int(request.args.get('post_id'))
    post = Post.query.get(post_id)
    tree = get_spread_tree(post.root_post_id)
    return render_template("graph.html", tree=tree, post=post)

@app.route('/images/<filename>')
def get_image(filename):
    return send_from_directory('temp', filename)

if __name__ == '__main__':
    app.run(debug=True)