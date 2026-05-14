import base64
import io
import json
import warnings

import dash
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import ALL, Input, Output, State, callback_context, dash_table, dcc, html, no_update
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

try:
    from imblearn.over_sampling import SMOTE

    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False


# =========================
# App setup
# =========================

app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.BOOTSTRAP,
        "https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600;700&display=swap",
    ],
    suppress_callback_exceptions=True,
)
app.title = "ML Studio"
server = app.server

C = {
    "bg": "#07070f",
    "surface": "#0e0e1a",
    "card": "#141420",
    "border": "#252535",
    "accent": "#8b5cf6",
    "accent2": "#38bdf8",
    "text": "#e2e2f0",
    "muted": "#6b6b8a",
    "success": "#34d399",
    "warning": "#fbbf24",
    "error": "#f87171",
}

MODEL_NAMES = {
    "rf": "Random Forest",
    "svm": "SVM",
    "lr": "Logistic Regression",
    "knn": "KNN",
}


# =========================
# UI first
# =========================

def sidebar():
    steps = ["Upload", "Preprocess", "Model", "Params", "Train", "Results", "Predict"]
    return html.Div(
        [
            html.Div(["ML", html.Em("Studio")], className="sidebar-logo"),
            *[
                html.Div([html.Span(f"{i:02}", className="nav-step"), html.Span(step)], className="nav-item")
                for i, step in enumerate(steps, 1)
            ],
            html.Div("Compact Full Version", className="sidebar-footer"),
        ],
        className="sidebar",
    )


def header(title, subtitle):
    return html.Div([html.Div(title, className="page-title"), html.Div(subtitle, className="page-subtitle")], className="page-header")


def card(title, children):
    return html.Div([html.Div(title, className="card-title"), children], className="card-panel")


def stat(label, value, color=None):
    return html.Div(
        [html.Div(str(value), className="stat-val", style={"color": color or C["accent2"]}), html.Div(label, className="stat-lbl")],
        className="stat-badge",
    )


def dropdown(id_, options, value=None):
    return dcc.Dropdown(id=id_, options=[{"label": x, "value": x} for x in options], value=value, clearable=False, className="dash-dropdown")


def radio(id_, options, value):
    return dcc.RadioItems(
        id=id_,
        options=[{"label": f" {label}", "value": val} for label, val in options],
        value=value,
        inputStyle={"marginRight": "8px"},
        labelStyle={"display": "block", "marginBottom": "8px", "fontSize": "13px"},
    )


def row(label, control):
    return html.Div([html.Div(label, className="param-inline-label"), html.Div(control, className="param-inline-control")], className="param-inline-row")


def slider(label_id, slider_id, text, min_, max_, value, step=1):
    return html.Div(
        [html.Div([text, html.Span(str(value), className="param-val")], id=label_id, className="param-slider-label"), dcc.Slider(id=slider_id, min=min_, max=max_, step=step, value=value)],
        className="param-slider-row",
    )


def upload_ui():
    # Upload UI: lets the user load a CSV, then reserves spaces for status and preview.
    return html.Div(
        [
            header("Upload Dataset", "Upload any CSV classification dataset."),
            card(
                "DATA SOURCE",
                dcc.Upload(
                    id="upload-data",
                    children=html.Div([html.Div("CSV", className="upload-icon"), html.Div([html.B("Click to upload"), " or drag and drop"], className="upload-text")]),
                    className="upload-zone",
                    accept=".csv",
                ),
            ),
            html.Div(id="upload-status", style={"marginTop": "14px"}),
            html.Div(id="preview"),
        ]
    )


# Callback: reads the uploaded CSV and fills the upload preview plus the next controls UI.
@app.callback(
    Output("df-store", "data"),
    Output("upload-status", "children"),
    Output("preview", "children"),
    Output("controls", "children"),
    Input("upload-data", "contents"),
    State("upload-data", "filename"),
    prevent_initial_call=True,
)
def upload_file(contents, filename):
    try:
        encoded = contents.split(",", 1)[1]
        df = pd.read_csv(io.StringIO(base64.b64decode(encoded).decode("utf-8")))
        msg = html.Div(f"{filename} uploaded - {len(df):,} rows - {len(df.columns)} columns", className="alert-success")
        return df.to_json(orient="split"), msg, preview_ui(df), controls_ui(df)
    except Exception as e:
        return None, html.Div(f"Upload error: {e}", className="alert-error"), "", ""

# Data Preview
def preview_ui(df):
    # Preview UI: summarizes the uploaded dataframe and shows the first rows.
    badges = html.Div(
        [
            stat("Rows", f"{len(df):,}"),
            stat("Columns", len(df.columns)),
            stat("Nulls", int(df.isna().sum().sum()), C["warning"]),
            stat("Numeric", len(df.select_dtypes(include="number").columns)),
            stat("Categorical", len(df.select_dtypes(exclude="number").columns)),
        ],
        style={"display": "flex", "gap": "10px", "marginBottom": "20px", "flexWrap": "wrap"},
    )

    table = dash_table.DataTable(
        data=df.head(8).to_dict("records"),
        columns=[{"name": col, "id": col} for col in df.columns],
        page_size=8,
        style_table={"overflowX": "auto"},
        style_cell={
            "backgroundColor": C["surface"],
            "color": C["text"],
            "border": f"1px solid {C['border']}",
            "fontSize": "12px",
            "padding": "8px 12px",
            "maxWidth": "160px",
            "overflow": "hidden",
            "textOverflow": "ellipsis",
        },
        style_header={"backgroundColor": C["card"], "color": C["accent2"], "fontWeight": "700"},
    )
    return card("DATA PREVIEW", html.Div([badges, table]))


def controls_ui(df):
    # Controls UI: all model settings live here, with callback targets kept as empty Divs.
    cols = [{"label": col, "value": col} for col in df.columns]
    models = [{"label": name, "value": key} for key, name in MODEL_NAMES.items()]
    smote_text = "SMOTE oversampling" if HAS_SMOTE else "SMOTE oversampling (install imbalanced-learn)"

    return html.Div(
        [
            header("Preprocessing", "Choose target, preprocessing, split, model, and parameters."),
            card(
                "TARGET & PREPROCESSING",
                html.Div(
                    [
                        row("Target Column", dcc.Dropdown(id="target", options=cols, placeholder="Select target...", className="dash-dropdown")),
                        html.Div(id="target-info", style={"marginTop": "12px", "marginBottom": "10px"}),
                        row("Missing Values", radio("missing", [("Fill values", "fill"), ("Drop rows", "drop")], "fill")),
                        row("Scale Numeric Features", radio("scale", [("Yes", "yes"), ("No", "no")], "yes")),
                        html.Div(id="split-label", children=["Test Size", html.Span("20%", className="param-val")], className="param-label"),
                        dcc.Slider(id="test-size", min=0.1, max=0.5, step=0.05, value=0.2),
                    ]
                ),
            ),
            card(
                "MODEL & PARAMETERS",
                html.Div(
                    [
                        row("Model", dcc.Dropdown(id="model", options=models, value="rf", clearable=False, className="dash-dropdown")),
                        row("Class Imbalance", radio("imbalance", [(smote_text, "smote"), ("class_weight balanced", "balanced"), ("None", "none")], "none")),
                        html.Div(id="params"),
                        html.Button("Train Model", id="train-btn", className="btn-primary", n_clicks=0),
                        html.Div(id="train-status", style={"marginTop": "14px"}),
                    ]
                ),
            ),
            html.Div(id="results"),
            html.Div(id="predict-area"),
        ]
    )


def target_info_ui(df, target):
    # Target info UI: gives a quick class-count and balance summary for the selected target.
    counts = df[target].dropna().astype(str).value_counts()
    if counts.empty:
        return html.Div("This target column has no values.", className="alert-error")

    balance = counts.min() / counts.max() if len(counts) > 1 else 1
    is_balanced = balance >= 0.5
    badges = html.Div(
        [
            stat("Classes", df[target].nunique()),
            stat("Most Common", str(counts.index[0])[:14]),
            stat("Least Common", str(counts.index[-1])[:14]),
            stat("Balance", "Balanced" if is_balanced else "Imbalanced", C["success"] if is_balanced else C["warning"]),
        ],
        style={"display": "flex", "gap": "10px", "flexWrap": "wrap"},
    )
    return html.Div([html.Div("TARGET INFO", className="card-title"), badges], style={"marginBottom": "12px"})


# Callback: updates target summary when the target dropdown changes.
@app.callback(
    Output("target-info", "children"),
    Input("target", "value"),
    State("df-store", "data"),
    prevent_initial_call=True,
)
def show_target_info(target, df_json):
    if not target or not df_json:
        return ""
    return target_info_ui(read_df(df_json), target)


def params_ui(model):
    # Params UI: renders every model's controls and only displays the selected model block.
    rf = html.Div(
        [
            slider("rf-n-label", "rf-n", "n_estimators", 10, 500, 100),
            slider("rf-depth-label", "rf-depth", "max_depth", 1, 30, 10),
            slider("rf-split-label", "rf-split", "min_samples_split", 2, 20, 2),
            row("criterion", dropdown("rf-criterion", ["gini", "entropy"], "gini")),
        ],
        style={"display": "block" if model == "rf" else "none"},
    )
    svm = html.Div(
        [
            slider("svm-c-label", "svm-c", "C", 0.01, 10, 1, 0.01),
            row("kernel", dropdown("svm-kernel", ["rbf", "linear"], "rbf")),
            row("gamma", dropdown("svm-gamma", ["scale", "auto"], "scale")),
            row("probability", radio("svm-prob", [("Yes", "yes"), ("No", "no")], "yes")),
        ],
        style={"display": "block" if model == "svm" else "none"},
    )
    lr = html.Div(
        [
            slider("lr-c-label", "lr-c", "C", 0.001, 10, 1, 0.001),
            row("solver", dropdown("lr-solver", ["lbfgs", "liblinear"], "lbfgs")),
            row("penalty", dropdown("lr-penalty", ["l2", "none"], "l2")),
            slider("lr-iter-label", "lr-iter", "max_iter", 100, 2000, 200),
        ],
        style={"display": "block" if model == "lr" else "none"},
    )
    knn = html.Div(
        [
            slider("knn-n-label", "knn-n", "n_neighbors", 1, 20, 5),
            row("metric", dropdown("knn-metric", ["euclidean", "manhattan", "minkowski"], "euclidean")),
        ],
        style={"display": "block" if model == "knn" else "none"},
    )
    return html.Div([rf, svm, lr, knn])


# Callback: switches the visible parameter controls according to the selected model.
@app.callback(Output("params", "children"), Input("model", "value"), prevent_initial_call=False)
def show_params(model):
    return params_ui(model or "rf")


# Callback: keeps slider labels in sync with their current values.
@app.callback(
    Output("split-label", "children"),
    Output("rf-n-label", "children"),
    Output("rf-depth-label", "children"),
    Output("rf-split-label", "children"),
    Output("svm-c-label", "children"),
    Output("lr-c-label", "children"),
    Output("lr-iter-label", "children"),
    Output("knn-n-label", "children"),
    Input("test-size", "value"),
    Input("rf-n", "value", allow_optional=True),
    Input("rf-depth", "value", allow_optional=True),
    Input("rf-split", "value", allow_optional=True),
    Input("svm-c", "value", allow_optional=True),
    Input("lr-c", "value", allow_optional=True),
    Input("lr-iter", "value", allow_optional=True),
    Input("knn-n", "value", allow_optional=True),
    prevent_initial_call=True,
)
def update_labels(test, rf_n, rf_depth, rf_split, svm_c, lr_c, lr_iter, knn_n):
    return (
        ["Test Size", html.Span(f"{int((test or 0.2) * 100)}%", className="param-val")],
        ["n_estimators", html.Span(str(rf_n or 100), className="param-val")],
        ["max_depth", html.Span(str(rf_depth or 10), className="param-val")],
        ["min_samples_split", html.Span(str(rf_split or 2), className="param-val")],
        ["C", html.Span(str(round(svm_c or 1, 3)), className="param-val")],
        ["C", html.Span(str(round(lr_c or 1, 3)), className="param-val")],
        ["max_iter", html.Span(str(lr_iter or 200), className="param-val")],
        ["n_neighbors", html.Span(str(knn_n or 5), className="param-val")],
    )


def results_ui(scores, cm_fig, fi_fig=None):
    # Results UI: shows training metrics, confusion matrix, and optional feature importance.
    metrics = html.Div(
        [
            html.Div([html.Div(f"{scores['acc']:.1%}", className="metric-value"), html.Div("Accuracy", className="metric-label")], className="metric-card"),
            html.Div([html.Div(f"{scores['prec']:.1%}", className="metric-value"), html.Div("Precision", className="metric-label")], className="metric-card"),
            html.Div([html.Div(f"{scores['rec']:.1%}", className="metric-value"), html.Div("Recall", className="metric-label")], className="metric-card"),
            html.Div([html.Div(str(scores["classes"]), className="metric-value"), html.Div("Classes", className="metric-label")], className="metric-card"),
        ],
        style={"display": "grid", "gridTemplateColumns": "repeat(4, 1fr)", "gap": "16px", "marginBottom": "24px"},
    )
    children = [header("Results", "Training complete."), metrics, card("CONFUSION MATRIX", dcc.Graph(figure=cm_fig, config={"displayModeBar": False}))]
    if fi_fig:
        children.append(card("FEATURE IMPORTANCE", dcc.Graph(figure=fi_fig, config={"displayModeBar": False})))
    return html.Div(children)


def predict_ui(info):
    # Predict UI: builds one input per feature using the training metadata.
    inputs = []
    for col, item in info.items():
        if item["type"] == "num":
            control = dcc.Input(id={"type": "pred", "col": col}, type="number", value=round(item["mean"], 4), className="predict-number-input")
            hint = f"{item['min']:.2f} to {item['max']:.2f}"
        else:
            control = dcc.Input(id={"type": "pred", "col": col}, type="text", value=item["example"], className="predict-text-input")
            hint = "text value"
        inputs.append(html.Div([html.Div(col, className="predict-input-label"), control, html.Div(hint, className="predict-input-hint")], className="predict-input-group"))

    return html.Div(
        [
            header("Predict", "Enter feature values and run prediction."),
            card(
                "INPUT FEATURES",
                html.Div(
                    [
                        html.Div(inputs, style={"display": "grid", "gridTemplateColumns": "repeat(2, minmax(230px, 1fr))", "gap": "16px"}),
                        html.Br(),
                        html.Button("Predict", id="predict-btn", className="btn-primary", n_clicks=0),
                        html.Div(id="prediction", style={"marginTop": "16px"}),
                    ]
                ),
            ),
        ]
    )


# Callback: trains the selected model and renders both results and prediction inputs.
@app.callback(
    Output("train-status", "children"),
    Output("results", "children"),
    Output("predict-area", "children"),
    Output("train-store", "data"),
    Input("train-btn", "n_clicks"),
    State("df-store", "data"),
    State("target", "value"),
    State("model", "value"),
    State("missing", "value"),
    State("scale", "value"),
    State("test-size", "value"),
    State("imbalance", "value"),
    State("rf-n", "value", allow_optional=True),
    State("rf-depth", "value", allow_optional=True),
    State("rf-split", "value", allow_optional=True),
    State("rf-criterion", "value", allow_optional=True),
    State("svm-c", "value", allow_optional=True),
    State("svm-kernel", "value", allow_optional=True),
    State("svm-gamma", "value", allow_optional=True),
    State("svm-prob", "value", allow_optional=True),
    State("lr-c", "value", allow_optional=True),
    State("lr-solver", "value", allow_optional=True),
    State("lr-penalty", "value", allow_optional=True),
    State("lr-iter", "value", allow_optional=True),
    State("knn-n", "value", allow_optional=True),
    State("knn-metric", "value", allow_optional=True),
    prevent_initial_call=True,
)
def train_model(n, df_json, target, model, missing, scale, test, imbalance, *param_values):
    if not n:
        return no_update, no_update, no_update, no_update
    if not target:
        return html.Div("Select target column first", className="alert-error"), "", "", None

    try:
        df = read_df(df_json)
        params = get_params(param_values)
        scores, cm, fi, store = train_pipeline(df, target, model, missing, scale, test, imbalance, params)
        return html.Div("Training done", className="alert-success"), results_ui(scores, cm, fi), predict_ui(store["info"]), json.dumps(store)
    except Exception as e:
        return html.Div(f"Training error: {e}", className="alert-error"), "", "", None


def prediction_result_ui(label, probabilities=None):
    # Prediction result UI: highlights the predicted class and lists class probabilities.
    rows = []
    for item in probabilities or []:
        color = C["accent2"] if item["is_pred"] else C["muted"]
        rows.append(
            html.Div(
                [
                    html.Div(
                        [
                            html.Span(str(item["class"]), style={"fontSize": "13px", "fontWeight": "700" if item["is_pred"] else "500"}),
                            html.Span(f"{item['prob']:.1%}", style={"fontFamily": "Space Mono", "fontSize": "12px", "color": color}),
                        ],
                        style={"display": "flex", "justifyContent": "space-between", "marginBottom": "5px"},
                    ),
                    html.Div(
                        style={
                            "height": "6px",
                            "borderRadius": "4px",
                            "width": f"{item['prob'] * 100:.1f}%",
                            "background": f"linear-gradient(to right, {C['accent']}, {C['accent2']})" if item["is_pred"] else C["border"],
                            "marginBottom": "10px",
                        }
                    ),
                ]
            )
        )

    return html.Div(
        [
            html.Div("PREDICTED CLASS", className="predict-result-label"),
            html.Div(str(label), className="predict-result-value"),
            html.Div("CLASS PROBABILITIES", className="predict-result-label", style={"marginTop": "18px"}),
            *rows,
        ],
        className="predict-result",
    )


# Callback: predicts one row from the generated feature inputs.
@app.callback(
    Output("prediction", "children"),
    Input("predict-btn", "n_clicks"),
    State({"type": "pred", "col": ALL}, "value"),
    State({"type": "pred", "col": ALL}, "id"),
    State("df-store", "data"),
    State("train-store", "data"),
    prevent_initial_call=True,
)
def predict(n, values, ids, df_json, store_json):
    if not n:
        return no_update

    try:
        store = json.loads(store_json)
        df = read_df(df_json)
        params = store["params"].copy()
        params["svm_prob"] = "yes"
        row_values = {item["col"]: val for item, val in zip(ids, values)}

        X, y, info, num_cols, cat_cols, cat_encoders, target_encoder = clean_encode(df.drop(columns=[store["target"]]), df[store["target"]], store["target"], store["missing"])

        if store["scale"] == "yes" and num_cols:
            scaler = StandardScaler()
            X[num_cols] = scaler.fit_transform(X[num_cols])

        row_data = {}
        for col in store["feature_cols"]:
            if col in cat_cols:
                classes = np.array(cat_encoders[col])
                value = str(row_values.get(col, ""))
                if value not in classes:
                    value = classes[0]
                row_data[col] = int(np.where(classes == value)[0][0])
            else:
                row_data[col] = float(row_values.get(col) or 0)

        row = pd.DataFrame([row_data], columns=store["feature_cols"])
        if store["scale"] == "yes" and num_cols:
            row[num_cols] = scaler.transform(row[num_cols])

        clf = build_model(store["model"], params, store["imbalance"])
        clf.fit(X, y)
        pred = clf.predict(row)[0]
        label = target_encoder.classes_[pred]
        probabilities = None
        if hasattr(clf, "predict_proba"):
            probabilities = [
                {"class": cls, "prob": prob, "is_pred": i == pred}
                for i, (cls, prob) in enumerate(zip(target_encoder.classes_, clf.predict_proba(row)[0]))
            ]

        return prediction_result_ui(label, probabilities)
    except Exception as e:
        return html.Div(f"Prediction error: {e}", className="alert-error")


app.layout = html.Div(
    [dcc.Store(id="df-store"), dcc.Store(id="train-store"), sidebar(), html.Div([upload_ui(), html.Div(id="controls")], className="main-content")],
    style={"background": C["bg"], "minHeight": "100vh"},
)


# =========================
# ML helpers
# =========================

def read_df(data):
    return pd.read_json(io.StringIO(data), orient="split")


def get_params(values):
    keys = [
        "rf_n", "rf_depth", "rf_split", "rf_criterion",
        "svm_c", "svm_kernel", "svm_gamma", "svm_prob",
        "lr_c", "lr_solver", "lr_penalty", "lr_iter",
        "knn_n", "knn_metric",
    ]
    params = dict(zip(keys, values))
    defaults = {
        "rf_n": 100, "rf_depth": 10, "rf_split": 2, "rf_criterion": "gini",
        "svm_c": 1, "svm_kernel": "rbf", "svm_gamma": "scale", "svm_prob": "yes",
        "lr_c": 1, "lr_solver": "lbfgs", "lr_penalty": "l2", "lr_iter": 200,
        "knn_n": 5, "knn_metric": "euclidean",
    }
    return {key: params.get(key) or val for key, val in defaults.items()}


def inspect_features(X):
    info, num_cols, cat_cols = {}, [], []
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            info[col] = {"type": "num", "min": float(X[col].min()), "max": float(X[col].max()), "mean": float(X[col].mean())}
            num_cols.append(col)
        else:
            values = [str(x) for x in X[col].dropna().unique()]
            mode = X[col].mode()
            info[col] = {"type": "cat", "values": values, "example": str(mode.iloc[0]) if len(mode) else (values[0] if values else "")}
            cat_cols.append(col)
    return info, num_cols, cat_cols


def clean_encode(X, y, target, missing):
    df = pd.concat([X, y.rename(target)], axis=1).dropna(subset=[target])
    X, y = df.drop(columns=[target]).copy(), df[target].astype(str)
    info, num_cols, cat_cols = inspect_features(X)

    if missing == "fill":
        for col in num_cols:
            X[col] = X[col].fillna(X[col].median())
        for col in cat_cols:
            X[col] = X[col].fillna(info[col]["example"] or "Unknown")
    else:
        mask = X.notna().all(axis=1)
        X, y = X[mask], y[mask]

    cat_encoders = {}
    for col in cat_cols:
        enc = LabelEncoder()
        X[col] = enc.fit_transform(X[col].astype(str))
        cat_encoders[col] = enc.classes_.tolist()

    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(y)
    return X, y, info, num_cols, cat_cols, cat_encoders, target_encoder


def build_model(model, p, imbalance):
    balanced = imbalance == "balanced"
    if model == "rf":
        depth = int(p["rf_depth"]) if int(p["rf_depth"]) < 30 else None
        return RandomForestClassifier(
            n_estimators=int(p["rf_n"]),
            max_depth=depth,
            min_samples_split=int(p["rf_split"]),
            criterion=p["rf_criterion"],
            class_weight="balanced" if balanced else None,
            random_state=42,
            n_jobs=-1,
        )
    if model == "svm":
        return SVC(
            C=float(p["svm_c"]),
            kernel=p["svm_kernel"],
            gamma=p["svm_gamma"],
            probability=p["svm_prob"] == "yes",
            class_weight="balanced" if balanced else None,
            random_state=42,
        )
    if model == "knn":
        return KNeighborsClassifier(n_neighbors=int(p["knn_n"]), metric=p["knn_metric"])

    penalty = p["lr_penalty"] if p["lr_penalty"] != "none" else None
    if p["lr_solver"] == "liblinear" and penalty is None:
        penalty = "l2"
    return LogisticRegression(
        C=float(p["lr_c"]),
        solver=p["lr_solver"],
        penalty=penalty,
        max_iter=int(p["lr_iter"]),
        class_weight="balanced" if balanced else None,
        random_state=42,
    )


def train_pipeline(df, target, model, missing, scale, test_size, imbalance, params):
    X = df.drop(columns=[target])
    y = df[target]
    X, y, info, num_cols, cat_cols, cat_encoders, target_encoder = clean_encode(X, y, target, missing)

    if len(np.unique(y)) < 2:
        raise ValueError("Target must contain at least 2 classes")

    stratify = y if min(np.bincount(y)) >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=stratify)

    scaler_data = None
    if scale == "yes" and num_cols:
        scaler = StandardScaler()
        X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
        X_test[num_cols] = scaler.transform(X_test[num_cols])
        scaler_data = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}

    real_imbalance = imbalance
    if imbalance == "smote" and HAS_SMOTE:
        try:
            X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
        except Exception:
            real_imbalance = "none"
    elif imbalance == "smote":
        real_imbalance = "none"

    clf = build_model(model, params, real_imbalance)
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)

    scores = {
        "acc": accuracy_score(y_test, pred),
        "prec": precision_score(y_test, pred, average="weighted", zero_division=0),
        "rec": recall_score(y_test, pred, average="weighted", zero_division=0),
        "classes": len(target_encoder.classes_),
    }
    store = {
        "target": target, "model": model, "missing": missing, "scale": scale, "test_size": test_size,
        "imbalance": real_imbalance, "params": params, "info": info, "num_cols": num_cols,
        "cat_cols": cat_cols, "cat_encoders": cat_encoders, "target_classes": target_encoder.classes_.tolist(),
        "feature_cols": X.columns.tolist(), "scaler": scaler_data,
    }
    return scores, confusion_fig(y_test, pred, target_encoder.classes_), importance_fig(clf, X.columns, model), store


def confusion_fig(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred)
    fig = go.Figure(go.Heatmap(z=cm, x=classes, y=classes, text=cm, texttemplate="%{text}", colorscale=[[0, C["bg"]], [0.5, C["accent"]], [1, C["accent2"]]]))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color=C["text"], height=360, margin=dict(l=40, r=40, t=20, b=40))
    return fig


def importance_fig(clf, columns, model):
    if model != "rf":
        return None
    s = pd.Series(clf.feature_importances_, index=columns).sort_values().tail(15)
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=C["accent2"]))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color=C["text"], height=320, margin=dict(l=20, r=20, t=10, b=30))
    return fig


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=8050, use_reloader=False)