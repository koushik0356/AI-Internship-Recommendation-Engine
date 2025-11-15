# Routes for the internship recommendation engine
import os
import time
from werkzeug.utils import secure_filename
from flask import Blueprint, jsonify, request, render_template, redirect, url_for, session as flask_session, abort, current_app
from .db import get_session
from .models import Candidate, Internship

from .ml_model import compute_recommendations
from .resume_parser import process_resume
import json

bp = Blueprint('main', __name__)

# --- End of TF-IDF Helpers ---


@bp.route('/submit-internship', methods=['POST'])
def submit_internship():
    """Handle internship submission from the new structured form."""
    try:
        session = get_session()

        # --- 1. Get all structured data from the form ---
        title = request.form.get('title')
        sector = request.form.get('sector')
        area_field = request.form.get('area_field')
        openings_str = request.form.get('openings')
        description = request.form.get('description')
        state = request.form.get('state')
        district = request.form.get('district')
        min_qualification = request.form.get('qualification')
        course = request.form.get('course')
        specialization = request.form.get('specialization')

        # --- 2. Process lists and complex data ---

        # Build Score Requirements List
        score_requirements = []
        score_qual_levels = request.form.getlist('score_qual_level[]')
        score_types = request.form.getlist('score_type[]')
        score_values = request.form.getlist('score_value[]')

        for i in range(len(score_qual_levels)):
            if score_qual_levels[i] and score_types[i] and score_values[i]:
                try:
                    score_requirements.append({
                        "qualification": score_qual_levels[i],
                        "type": score_types[i],
                        "value": float(score_values[i])
                    })
                except ValueError:
                    pass # Ignore invalid score value

        # Build Skill Lists (robust: accept *_hidden or plain names, CSV or JSON-like)
        def _parse_csv(name_primary: str, fallback_name: str) -> list:
            raw = request.form.get(name_primary)
            if not raw:
                raw = request.form.get(fallback_name, '')
            # Try JSON-style ["a","b"]
            items = []
            txt = (raw or '').strip()
            if txt.startswith('[') and txt.endswith(']'):
                try:
                    import json as _json
                    loaded = _json.loads(txt)
                    if isinstance(loaded, list):
                        items = [str(x).strip() for x in loaded if str(x).strip()]
                except Exception:
                    items = []
            if not items:
                import re as _re
                # Split on comma, semicolon, or newline
                parts = [_s.strip() for _s in _re.split(r'[\,\;\n]+', txt) if _s.strip()]
                # If still one part containing spaces, split on whitespace as last resort
                if len(parts) == 1 and ' ' in parts[0]:
                    parts = [_s for _s in parts[0].split() if _s]
                items = parts
            return items

        required_skills = _parse_csv('required_skills_hidden', 'required_skills')
        preferred_skills = _parse_csv('preferred_skills_hidden', 'preferred_skills')

        # Build Special Requirements List (Fixed splitting by newline)
        # Special Requirements (robust: accept hidden or plain, newline or comma separated)
        special_raw = request.form.get('special_requirements_hidden')
        if not special_raw:
            special_raw = request.form.get('special_requirements', '')
        special_txt = (special_raw or '').strip()
        # Try JSON first
        special_requirements_list = []
        if special_txt.startswith('[') and special_txt.endswith(']'):
            try:
                import json as _json
                loaded = _json.loads(special_txt)
                if isinstance(loaded, list):
                    special_requirements_list = [str(x).strip() for x in loaded if str(x).strip()]
            except Exception:
                special_requirements_list = []
        if not special_requirements_list:
            import re as _re
            parts = [_s.strip() for _s in _re.split(r'[\n\,\;]+', special_txt) if _s.strip()]
            special_requirements_list = parts

        # --- 3. Get the "Other Requirements" from Section 4 ---
        # Removed non-existent columns in DB schema (backlogs/license/age)

        # Convert types for the database
        openings = int(openings_str) if openings_str and openings_str.isdigit() else None
        # Not stored: min/max age, licenses

        # --- 4. Create and Save the Internship Object ---
        internship = Internship(
            title=title,
            sector=sector,
            area_field=area_field,
            openings=openings,
            description=description,
            state=state,
            district=district,
            min_qualification=min_qualification,
            course=course,
            specialization=specialization,
            score_requirements=score_requirements, # Pass the Python list
            required_skills=required_skills,
            preferred_skills=preferred_skills,
            special_requirements_list=special_requirements_list
            # Note: tfidf_text is NOT saved. It will be generated at runtime.
        )

        session.add(internship)
        session.commit()

        return redirect(url_for('main.index')) # Redirect to home or success page

    except Exception as e:
        session.rollback()
        print(f"Error in submit_internship: {e}")
        # Re-raise the error to see the full traceback in the debugger
        raise e
    finally:
        session.close()





# --- UI Routes ---

@bp.route('/post-internship', methods=['GET'])
def post_internship_form():
    return render_template('post_internship.html')

# Alias endpoint names to match templates
bp.add_url_rule('/post-internship', endpoint='post_internship', view_func=post_internship_form)

@bp.route('/')
def index():
    return render_template('landing.html')

@bp.route('/demo')
def demo():
    """Demo mode selector."""
    session = get_session()
    candidates = session.query(Candidate).limit(100).all()
    session.close()
    return render_template('login.html', candidates=candidates)

@bp.post('/demo/login')
def demo_login():
    """Handle demo login as candidate."""
    candidate_id = request.form.get('candidate_id')
    if not candidate_id:
        return redirect(url_for('main.demo'))
    flask_session['candidate_id'] = int(candidate_id)
    return redirect(url_for('main.dashboard'))



@bp.route('/create-profile', methods=['GET'])
def create_profile_form():
    return render_template('create_profile.html')

bp.add_url_rule('/create-profile', endpoint='create_profile', view_func=create_profile_form)

@bp.route('/create-profile-submit', methods=['POST'])
def create_profile_submit():
    session = get_session()
    # Basic fields - Corrected to match HTML form names
    first_name = request.form.get('first_name')
    last_name = request.form.get('last_name')
    email = request.form.get('email')
    phone = request.form.get('mobile_number')
    alt_phone = request.form.get('alternate_mobile')
    address1 = request.form.get('perm_address_line1')
    address2 = request.form.get('perm_address_line2')
    state = request.form.get('perm_state')
    district = request.form.get('perm_district')
    pincode = request.form.get('perm_pincode')
    dob = request.form.get('date_of_birth')
    gender = request.form.get('gender')
    category = request.form.get('category')
    profile_text = request.form.get('profile_text')

    # Dynamic education lists
    edu_qual = request.form.getlist('qualification_level[]')
    edu_course = request.form.getlist('course[]')
    edu_spec = request.form.getlist('specialization[]')
    edu_unit = request.form.getlist('score_type[]')
    edu_score = request.form.getlist('score_value[]')
    edu_status = request.form.getlist('status[]')
    education_history = []
    for i in range(len(edu_qual)):
        try:
            education_history.append({
                "level": edu_qual[i],
                "course": edu_course[i] if i < len(edu_course) else "Not Applicable",
                "status": edu_status[i] if i < len(edu_status) else "Completed",
                "score_type": edu_unit[i] if i < len(edu_unit) else "percentage",
                "score_value": float(edu_score[i]) if i < len(edu_score) and edu_score[i] else 0.0,
                "specialization": edu_spec[i] if i < len(edu_spec) else "Not Applicable",
            })
        except Exception:
            pass

    # Skills and languages
    skills = [s.strip() for s in (request.form.get('skills') or '').split(',') if s.strip()]
    languages_raw = [s.strip() for s in (request.form.get('languages') or '').split(';') if s.strip()]
    languages = []
    for lang_entry in languages_raw:
        if ':' in lang_entry:
            name, proficiency = lang_entry.split(':', 1)
            languages.append(f"{name.strip()} ({proficiency.strip()})")
        else:
            languages.append(lang_entry)


    # --- Resume Processing ---
    resume_path = None
    resume_summary = None
    
    upload_folder = os.path.join(current_app.root_path, 'uploads', 'resumes')

    if 'resume_upload' in request.files:
        file = request.files['resume_upload']
        if file and file.filename:
            # Create a unique and secure filename
            email_prefix = (email or "user").split('@')[0]
            timestamp = int(time.time())
            filename = secure_filename(f"{timestamp}_{email_prefix}_{file.filename}")
            
            # Ensure the upload folder exists
            os.makedirs(upload_folder, exist_ok=True)

            # Save the file
            full_path = os.path.join(upload_folder, filename)
            file.save(full_path)
            
            # Process the resume to get summary
            try:
                _, summary = process_resume(full_path) # We only need the summary for now
                resume_path = full_path
                resume_summary = summary
            except Exception as e:
                print(f"Error processing resume {full_path}: {e}")
                pass # Log and continue without resume data

    # Check if a candidate with this email already exists
    candidate = session.query(Candidate).filter_by(email=email).first()

    if candidate:
        # Update existing candidate
        candidate.first_name = first_name
        candidate.last_name = last_name
        candidate.phone = phone
        candidate.alt_phone = alt_phone
        candidate.address1 = address1
        candidate.address2 = address2
        candidate.state = state
        candidate.district = district
        candidate.pincode = pincode
        candidate.gender = gender
        candidate.category = category
        candidate.profile_text = profile_text
        candidate.education = education_history
        candidate.skills = skills
        candidate.languages = languages
        if resume_path:
            candidate.resume_path = resume_path
        if resume_summary:
            candidate.resume_summary = resume_summary
    else:
        # Create new candidate
        candidate = Candidate(
            first_name=first_name,
            last_name=last_name,
            email=email,
            phone=phone,
            alt_phone=alt_phone,
            address1=address1,
            address2=address2,
            state=state,
            district=district,
            pincode=pincode,
            gender=gender,
            category=category,
            profile_text=profile_text,
            education=education_history,
            skills=skills,
            languages=languages,
            resume_path=resume_path,
            resume_summary=resume_summary
        )
        session.add(candidate)
    session.commit()
    session.close()
    return redirect(url_for('main.index'))


@bp.route('/dashboard')
def dashboard():
    # Check if candidate is in session
    candidate_id = flask_session.get('candidate_id')
    if not candidate_id:
        return redirect(url_for('main.demo'))

    db_session = get_session()
    
    # Get the candidate
    candidate = db_session.get(Candidate, int(candidate_id))
    if not candidate:
        abort(404) # Or redirect to login with an error
    
    # Get all internships for the "All Available" table
    all_jobs = db_session.query(Internship).all()

    # 1. Get the list of (Internship, score) tuples from your ML function
    #    (This is what you are already doing)
    recommendations_tuples = compute_recommendations(candidate_id)

    # 2. **NEW: Transform the tuples into a clean list of dictionaries**
    top_recs_list = []
    for (internship, score) in recommendations_tuples:
        top_recs_list.append({
            'title': internship.title,
            'sector': internship.sector,
            'field': internship.area_field,  # <-- FIX: Map 'area_field' to 'field'
            'state': internship.state,
            'district': internship.district,
            'score': score
        })

    # 3. Pass the new list of dictionaries to the template
    return render_template(
        'dashboard.html', 
        candidate=candidate, 
        jobs=all_jobs, 
        top_render=top_recs_list  # <-- PASS THE NEWLY CREATED LIST
    )

@bp.get('/logout')
def logout():
    """Log out the user."""
    flask_session.pop('candidate_id', None)
    return redirect(url_for('main.index'))


# --- Basic API Endpoints (for listing data) ---

@bp.get('/api/v1/candidates')
def list_candidates():
    session = get_session()
    rows = session.query(Candidate).limit(100).all()
    session.close()
    return jsonify([
        {
            "id": r.id,
            "email": r.email,
            "name": r.name,
            "state": r.state,
            "district": r.district,
            "education": r.education,
            "skills": r.skills,
            "profile_text": r.profile_text
        }
        for r in rows
    ])


@bp.get('/api/v1/internships')
def list_internships():
    session = get_session()
    rows = session.query(Internship).limit(100).all()
    session.close()
    return jsonify([
        {
            "id": r.id,
            "title": r.title,
            "sector": r.sector,
            "field": r.area_field,
            "state": r.state,
            "district": r.district,
            # Return the structured data
            "required_skills": r.required_skills,
            "preferred_skills": r.preferred_skills,
            "score_requirements": r.score_requirements,
            "special_requirements_list": r.special_requirements_list,
            # Return the text used for TF-IDF
            "tfidf_text": r.tfidf_text
        }
        for r in rows
    ])









