"""Flask application entry point."""
from flask import Flask
import os


def create_app():
    """Create and configure the Flask application."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    app = Flask(__name__)

    # Basic config from environment
    app.config["ENV"] = os.getenv("FLASK_ENV", "development")
    app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "change-me-in-production")

    # Folder for storing uploaded resumes
    app.config["UPLOAD_FOLDER"] = os.path.join(app.root_path, 'uploads', 'resumes')

    # Database settings
    db_user = os.getenv("DB_USER", "irp_user")
    db_password = os.getenv("DB_PASSWORD", "irp_password")
    db_host = os.getenv("DB_HOST", "localhost")
    db_port = os.getenv("DB_PORT", "5432")
    db_name = os.getenv("DB_NAME", "irp_demo")
    db_schema = os.getenv("DB_SCHEMA", "public")

    database_url = f"postgresql+psycopg2://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}"
    app.config["DATABASE_URL"] = database_url

    # Initialize database (engine/session)
    from .db import init_db
    init_db(database_url, schema=db_schema, db_user=db_user)

    # Create tables if not exist
    from .db import engine, Base
    from . import models  # ensure models are imported for metadata
    Base.metadata.create_all(bind=engine)

    # Health endpoint
    @app.get("/api/v1/health")
    def health():
        return {"status": "ok"}

    # Import and register blueprints
    from . import routes
    app.register_blueprint(routes.bp)

    return app
