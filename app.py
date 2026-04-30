from __future__ import annotations

import os
from datetime import datetime

import pandas as pd
import plotly.express as px
from flask import Flask, Response, flash, redirect, render_template, request, session, url_for
from sqlalchemy import and_
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from gemini_insights import BatchInsightsInput, generate_gemini_summary
from models import BatchUpload, Restaurant, Review, db

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-change-me")

# Local-only convenience; Vercel serverless does not provide durable disk.
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

database_url = os.environ.get("DATABASE_URL")
if database_url and database_url.startswith("postgres://"):
    # SQLAlchemy expects postgresql://
    database_url = database_url.replace("postgres://", "postgresql://", 1)

app.config["SQLALCHEMY_DATABASE_URI"] = database_url or "sqlite:///local.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db.init_app(app)
with app.app_context():
    db.create_all()


def analyze_review(text: str) -> tuple[dict, float, float, dict, dict]:
    sid = SentimentIntensityAnalyzer()
    vader_scores = sid.polarity_scores(text)

    textblob_analysis = TextBlob(text)
    polarity = float(textblob_analysis.sentiment.polarity)
    subjectivity = float(textblob_analysis.sentiment.subjectivity)

    aspect_scores = analyze_aspects(text)
    aspect_summaries = generate_summary(aspect_scores)

    return vader_scores, polarity, subjectivity, aspect_scores, aspect_summaries


def get_or_create_restaurant(name: str) -> Restaurant:
    name = (name or "").strip()
    if not name:
        name = "Default Restaurant"

    existing = Restaurant.query.filter_by(name=name).first()
    if existing:
        return existing

    r = Restaurant(name=name)
    db.session.add(r)
    db.session.commit()
    return r


def get_selected_restaurant_id() -> int | None:
    rid = session.get("restaurant_id")
    return int(rid) if rid is not None else None


def set_selected_restaurant_id(restaurant_id: int) -> None:
    session["restaurant_id"] = int(restaurant_id)


def parse_date_param(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        # Accept YYYY-MM-DD from <input type="date">
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def build_sentiment_trend_graph_json(restaurant_id: int | None, start: datetime | None, end: datetime | None):
    q = Review.query
    if restaurant_id:
        q = q.filter(Review.restaurant_id == restaurant_id)
    if start:
        q = q.filter(Review.created_at >= start)
    if end:
        q = q.filter(Review.created_at <= end)

    rows = q.order_by(Review.created_at.asc()).all()
    if not rows:
        return None

    df = pd.DataFrame(
        [
            {
                "date": r.created_at,
                "compound": (r.vader_scores or {}).get("compound"),
            }
            for r in rows
        ]
    )
    df = df.dropna(subset=["date", "compound"])
    if df.empty:
        return None

    fig = px.line(df, x="date", y="compound", title="Sentiment Over Time")
    return fig.to_json()

def analyze_aspects(text):
    aspects = {
        'service': ['service', 'waiter', 'waitress', 'staff', 'attentive', 'friendly', 'rude', 'slow'],
        'food': ['food', 'meal', 'dish', 'taste', 'appetizer', 'main course', 'dessert', 'flavor', 'overcooked'],
        'ambiance': ['ambiance', 'atmosphere', 'environment', 'decor', 'music', 'lighting', 'cozy', 'noisy', 'comfortable']
    }
    aspect_scores = {aspect: {'pos': 0, 'neg': 0, 'neu': 0, 'compound': 0} for aspect in aspects}
    sid = SentimentIntensityAnalyzer()
    
    for aspect, keywords in aspects.items():
        for keyword in keywords:
            if keyword in text.lower():
                scores = sid.polarity_scores(text)
                for key in scores:
                    aspect_scores[aspect][key] += scores[key]
    
    return aspect_scores

def generate_summary(aspect_scores):
    summaries = {}
    for aspect, scores in aspect_scores.items():
        if scores['compound'] >= 0.05:
            summaries[aspect] = f"The sentiment towards {aspect} is generally positive."
        elif scores['compound'] <= -0.05:
            summaries[aspect] = f"The sentiment towards {aspect} is generally negative."
        else:
            summaries[aspect] = f"The sentiment towards {aspect} is neutral."
    return summaries

@app.route('/')
def index():
    restaurants = Restaurant.query.order_by(Restaurant.name.asc()).all()
    if not restaurants:
        default_restaurant = get_or_create_restaurant("Default Restaurant")
        restaurants = [default_restaurant]

    selected_restaurant_id = request.args.get("restaurant_id", type=int) or get_selected_restaurant_id()
    if selected_restaurant_id is None:
        selected_restaurant_id = restaurants[0].id
        set_selected_restaurant_id(selected_restaurant_id)

    if selected_restaurant_id != get_selected_restaurant_id():
        set_selected_restaurant_id(selected_restaurant_id)

    recent_reviews = (
        Review.query.filter(Review.restaurant_id == selected_restaurant_id)
        .order_by(Review.created_at.desc())
        .limit(25)
        .all()
    )

    graphJSON = build_sentiment_trend_graph_json(selected_restaurant_id, None, None)
    return render_template(
        "index.html",
        restaurants=restaurants,
        selected_restaurant_id=selected_restaurant_id,
        reviews=recent_reviews,
        graphJSON=graphJSON,
    )

@app.route('/process', methods=['POST'])
def process():
    input_text = (request.form.get("inputText") or "").strip()
    if not input_text:
        flash("Please enter a review to analyze.", "warning")
        return redirect(url_for("index"))

    restaurant_id = request.form.get("restaurant_id", type=int) or get_selected_restaurant_id()
    if not restaurant_id:
        restaurant = get_or_create_restaurant("Default Restaurant")
        restaurant_id = restaurant.id
        set_selected_restaurant_id(restaurant_id)

    vader_scores, polarity, subjectivity, aspect_scores, aspect_summaries = analyze_review(input_text)

    r = Review(
        restaurant_id=restaurant_id,
        text=input_text,
        vader_scores=vader_scores,
        textblob_polarity=polarity,
        textblob_subjectivity=subjectivity,
        aspect_scores=aspect_scores,
        source="single",
    )
    db.session.add(r)
    db.session.commit()

    restaurants = Restaurant.query.order_by(Restaurant.name.asc()).all()
    recent_reviews = (
        Review.query.filter(Review.restaurant_id == restaurant_id)
        .order_by(Review.created_at.desc())
        .limit(25)
        .all()
    )
    graphJSON = build_sentiment_trend_graph_json(restaurant_id, None, None)

    return render_template(
        "index.html",
        restaurants=restaurants,
        selected_restaurant_id=restaurant_id,
        sentiment_scores=vader_scores,
        textblob_polarity=polarity,
        textblob_subjectivity=subjectivity,
        aspect_scores=aspect_scores,
        aspect_summaries=aspect_summaries,
        input_text=input_text,
        reviews=recent_reviews,
        graphJSON=graphJSON,
    )

@app.route('/upload', methods=['GET', 'POST'])
def upload_file():
    restaurants = Restaurant.query.order_by(Restaurant.name.asc()).all()
    if request.method == "POST":
        if "file" not in request.files:
            flash("No file selected.", "danger")
            return redirect(url_for("upload_file"))
        file = request.files["file"]
        if not file or not file.filename:
            flash("No file selected.", "danger")
            return redirect(url_for("upload_file"))

        restaurant_id = request.form.get("restaurant_id", type=int) or get_selected_restaurant_id()
        if not restaurant_id:
            restaurant_id = get_or_create_restaurant("Default Restaurant").id
            set_selected_restaurant_id(restaurant_id)

        filename = file.filename
        ext = os.path.splitext(filename.lower())[1]

        def parse_uploaded_texts() -> list[tuple[str, str | None]]:
            # Returns list of (text, restaurant_name_override)
            if ext == ".txt":
                lines = file.stream.read().decode("utf-8", errors="ignore").splitlines()
                return [(ln.strip(), None) for ln in lines if ln.strip()]

            if ext == ".csv":
                df = pd.read_csv(file.stream)
            elif ext in {".xlsx"}:
                df = pd.read_excel(file.stream)
            else:
                raise ValueError("Unsupported file type. Upload .txt, .csv, or .xlsx")

            # Normalize column names
            df.columns = [str(c).strip().lower() for c in df.columns]
            if "review" not in df.columns:
                raise ValueError("Missing required column: review")

            restaurant_col = "restaurant" if "restaurant" in df.columns else None
            pairs: list[tuple[str, str | None]] = []
            for _, row in df.iterrows():
                text = str(row.get("review") or "").strip()
                if not text or text.lower() == "nan":
                    continue
                rname = None
                if restaurant_col:
                    val = row.get(restaurant_col)
                    if val is not None:
                        rname = str(val).strip()
                        if rname.lower() == "nan" or not rname:
                            rname = None
                pairs.append((text, rname))
            return pairs

        try:
            parsed = parse_uploaded_texts()
        except Exception as e:
            flash(str(e), "danger")
            return redirect(url_for("upload_file"))

        if not parsed:
            flash("No reviews found in file.", "warning")
            return redirect(url_for("upload_file"))

        texts = parsed
        if not texts:
            flash("No reviews found in file.", "warning")
            return redirect(url_for("upload_file"))

        generate_insights = request.form.get("generate_insights") == "on"

        batch = BatchUpload(restaurant_id=restaurant_id, filename=filename, row_count=len(texts))
        db.session.add(batch)
        db.session.flush()

        inserted = 0
        scored_preview: list[tuple[float, str]] = []
        aspect_preview: dict[str, list[float]] = {"service": [], "food": [], "ambiance": []}
        restaurant_ids_used: set[int] = set()
        for text, restaurant_name_override in texts:
            rid = restaurant_id
            if restaurant_name_override:
                rid = get_or_create_restaurant(restaurant_name_override).id
            restaurant_ids_used.add(int(rid))
            vader_scores, polarity, subjectivity, aspect_scores, _aspect_summaries = analyze_review(text)

            c = (vader_scores or {}).get("compound")
            try:
                scored_preview.append((float(c), text))
            except (TypeError, ValueError):
                pass

            for a in ("service", "food", "ambiance"):
                sc = (aspect_scores.get(a) or {}).get("compound") if isinstance(aspect_scores, dict) else None
                try:
                    aspect_preview[a].append(float(sc))
                except (TypeError, ValueError):
                    pass

            db.session.add(
                Review(
                    restaurant_id=rid,
                    batch_id=batch.id,
                    text=text,
                    vader_scores=vader_scores,
                    textblob_polarity=polarity,
                    textblob_subjectivity=subjectivity,
                    aspect_scores=aspect_scores,
                    source="upload",
                )
            )
            inserted += 1

        # Optional Gemini insights (only for the selected restaurant batch flow).
        if generate_insights:
            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                flash("GEMINI_API_KEY is not set; skipping insights.", "warning")
            else:
                scored_preview.sort(key=lambda t: t[0])
                top_negative = [t for _, t in scored_preview[:5]]
                top_positive = [t for _, t in scored_preview[-5:]][::-1]

                def avg(vals: list[float]) -> float:
                    return (sum(vals) / len(vals)) if vals else 0.0

                pos_count = len([c for c, _ in scored_preview if c >= 0.05])
                neg_count = len([c for c, _ in scored_preview if c <= -0.05])
                neu_count = max(0, len(scored_preview) - pos_count - neg_count)
                avg_compound = avg([c for c, _ in scored_preview])

                restaurant = Restaurant.query.get(restaurant_id)
                data = BatchInsightsInput(
                    restaurant_name=(restaurant.name if restaurant else "Restaurant"),
                    row_count=inserted,
                    avg_compound=avg_compound,
                    pos_count=pos_count,
                    neg_count=neg_count,
                    neu_count=neu_count,
                    top_positive=top_positive,
                    top_negative=top_negative,
                    aspect_avgs={a: avg(v) for a, v in aspect_preview.items()},
                )
                try:
                    batch.gemini_summary = generate_gemini_summary(api_key, data)
                except Exception as e:
                    flash(f"Gemini insights failed: {e}", "warning")

        db.session.commit()
        flash(f"Uploaded {inserted} reviews.", "success")

        # If the upload routed rows into restaurant names from the file, the selected
        # restaurant may not contain the uploaded reviews. Redirect to a restaurant that does.
        redirect_restaurant_id = restaurant_id
        if restaurant_ids_used and int(restaurant_id) not in restaurant_ids_used:
            redirect_restaurant_id = sorted(restaurant_ids_used)[0]
            set_selected_restaurant_id(redirect_restaurant_id)
            flash("Switched dashboard to a restaurant from your file.", "info")

        return redirect(url_for("dashboard", restaurant_id=redirect_restaurant_id))

    selected_restaurant_id = get_selected_restaurant_id()
    return render_template(
        "upload.html",
        restaurants=restaurants,
        selected_restaurant_id=selected_restaurant_id,
    )

@app.route('/dashboard')
def dashboard():
    restaurants = Restaurant.query.order_by(Restaurant.name.asc()).all()
    if not restaurants:
        default_restaurant = get_or_create_restaurant("Default Restaurant")
        restaurants = [default_restaurant]

    restaurant_id = request.args.get("restaurant_id", type=int) or get_selected_restaurant_id() or restaurants[0].id
    set_selected_restaurant_id(restaurant_id)

    start = parse_date_param(request.args.get("start"))
    end = parse_date_param(request.args.get("end"))

    graphJSON = build_sentiment_trend_graph_json(restaurant_id, start, end)

    q = Review.query.filter(Review.restaurant_id == restaurant_id)
    filters = []
    if start:
        filters.append(Review.created_at >= start)
    if end:
        filters.append(Review.created_at <= end)
    if filters:
        q = q.filter(and_(*filters))

    sentiment_min = request.args.get("min_compound", type=float)
    if sentiment_min is not None:
        # Stored inside JSON; filter in Python for portability across DBs.
        rows_for_filter = q.order_by(Review.created_at.desc()).limit(1000).all()
        rows_for_filter = [
            r
            for r in rows_for_filter
            if (r.vader_scores or {}).get("compound") is not None
            and float((r.vader_scores or {}).get("compound")) >= float(sentiment_min)
        ]
        rows = rows_for_filter[:100]
        analysis_rows = rows_for_filter
    else:
        rows = q.order_by(Review.created_at.desc()).limit(100).all()
        analysis_rows = q.order_by(Review.created_at.desc()).limit(2000).all()

    # Aspect aggregates + top reviews
    aspects = ["service", "food", "ambiance"]
    aspect_compounds: dict[str, list[float]] = {a: [] for a in aspects}
    compounds: list[float] = []

    for r in analysis_rows:
        c = (r.vader_scores or {}).get("compound")
        if c is not None:
            try:
                compounds.append(float(c))
            except (TypeError, ValueError):
                pass

        a_scores = r.aspect_scores or {}
        for a in aspects:
            sc = (a_scores.get(a) or {}).get("compound")
            if sc is None:
                continue
            try:
                aspect_compounds[a].append(float(sc))
            except (TypeError, ValueError):
                continue

    aspect_df = pd.DataFrame(
        [
            {
                "aspect": a,
                "avg_compound": (sum(vals) / len(vals)) if vals else 0.0,
                "mentions": len(vals),
            }
            for a, vals in aspect_compounds.items()
        ]
    )
    aspectGraphJSON = None
    if not aspect_df.empty and aspect_df["mentions"].sum() > 0:
        fig = px.bar(
            aspect_df,
            x="aspect",
            y="avg_compound",
            color="avg_compound",
            hover_data=["mentions"],
            title="Aspect sentiment (avg compound)",
        )
        aspectGraphJSON = fig.to_json()

    histGraphJSON = None
    if len(compounds) >= 5:
        hist_df = pd.DataFrame({"compound": compounds})
        fig2 = px.histogram(hist_df, x="compound", nbins=20, title="Compound distribution")
        histGraphJSON = fig2.to_json()

    # Top +/- reviews
    scored = []
    for r in analysis_rows:
        c = (r.vader_scores or {}).get("compound")
        try:
            scored.append((float(c), r))
        except (TypeError, ValueError):
            continue
    scored.sort(key=lambda t: t[0])
    most_negative = [r for _, r in scored[:5]]
    most_positive = [r for _, r in scored[-5:]][::-1]

    return render_template(
        "dashboard.html",
        restaurants=restaurants,
        selected_restaurant_id=restaurant_id,
        start=(start.date().isoformat() if start else ""),
        end=(end.date().isoformat() if end else ""),
        min_compound=(sentiment_min if sentiment_min is not None else ""),
        graphJSON=graphJSON,
        aspectGraphJSON=aspectGraphJSON,
        histGraphJSON=histGraphJSON,
        recent_reviews=rows,
        most_positive=most_positive,
        most_negative=most_negative,
        batches=(
            BatchUpload.query.filter(BatchUpload.restaurant_id == restaurant_id)
            .order_by(BatchUpload.created_at.desc())
            .limit(5)
            .all()
        ),
    )


@app.route("/export.csv")
def export_csv():
    restaurant_id = request.args.get("restaurant_id", type=int) or get_selected_restaurant_id()
    if not restaurant_id:
        return Response("Missing restaurant", status=400)

    start = parse_date_param(request.args.get("start"))
    end = parse_date_param(request.args.get("end"))

    q = Review.query.filter(Review.restaurant_id == restaurant_id)
    if start:
        q = q.filter(Review.created_at >= start)
    if end:
        q = q.filter(Review.created_at <= end)

    rows = q.order_by(Review.created_at.asc()).all()
    df = pd.DataFrame(
        [
            {
                "created_at": r.created_at.isoformat() if r.created_at else "",
                "text": r.text,
                "compound": (r.vader_scores or {}).get("compound"),
                "pos": (r.vader_scores or {}).get("pos"),
                "neu": (r.vader_scores or {}).get("neu"),
                "neg": (r.vader_scores or {}).get("neg"),
                "textblob_polarity": r.textblob_polarity,
                "textblob_subjectivity": r.textblob_subjectivity,
                "source": r.source,
            }
            for r in rows
        ]
    )

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    return Response(
        csv_bytes,
        mimetype="text/csv",
        headers={
            "Content-Disposition": 'attachment; filename="reviews_export.csv"',
        },
    )


@app.post("/restaurant/<int:restaurant_id>/clear")
def clear_restaurant_data(restaurant_id: int):
    selected = get_selected_restaurant_id()
    if not selected or int(selected) != int(restaurant_id):
        return Response("Restaurant mismatch", status=400)

    confirm = (request.form.get("confirm") or "").strip().upper()
    if confirm != "DELETE":
        flash("Confirmation failed. Type DELETE to clear data.", "warning")
        return redirect(url_for("dashboard", restaurant_id=restaurant_id))

    # Delete dependent rows first (portable across DBs).
    Review.query.filter(Review.restaurant_id == restaurant_id).delete(synchronize_session=False)
    BatchUpload.query.filter(BatchUpload.restaurant_id == restaurant_id).delete(synchronize_session=False)
    db.session.commit()

    flash("Cleared reviews and batch uploads for this restaurant.", "success")
    return redirect(url_for("dashboard", restaurant_id=restaurant_id))

if __name__ == '__main__':
    app.run(debug=True)