import html
import pickle

import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(page_title="Next Word Prediction", page_icon="✍️", layout="wide")

# --------------------------------
# STYLES
# --------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap');

.stApp { color:#eef0ff; font-family:'Sora',sans-serif; background-color:#0c0a24;
    background-image:radial-gradient(circle at 10% 0%, #4c2a9e88, transparent 42%),
                     radial-gradient(circle at 95% 20%, #0891b266, transparent 38%); }
header[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1100px; padding-top:3.5rem; }

h1.title { font-size:clamp(2.3rem,5.5vw,4rem); font-weight:700; margin:0; padding:0;
    text-align:center; letter-spacing:-.02em;
    background:linear-gradient(90deg,#c4b5fd,#67e8f9);
    -webkit-background-clip:text; background-clip:text; color:transparent; }
p.intro { text-align:center; color:#b8bbdd; margin:.5rem 0 1.5rem; }

.stats { display:flex; flex-wrap:wrap; gap:14px; margin-bottom:2rem; }
.stats div { flex:1 1 180px; padding:14px 20px; border-radius:16px; color:#b8bbdd;
    background:#ffffff0d; border:1px solid #ffffff1f; font-size:.85rem; }
.stats b { display:block; font-size:1.5rem; color:#fff; }

label p, .stSlider div { color:#eef0ff !important; }
.stTextArea textarea { background:#17143a !important; color:#fff !important;
    caret-color:#67e8f9; font-size:1.05rem; line-height:1.7; }
.stTextArea textarea::placeholder { color:#8d90b8; }

.stButton button { background:#ffffff12; color:#eef0ff; border:1px solid #ffffff2e;
    border-radius:12px; transition:.2s; }
.stButton button:hover { color:#fff; border-color:#67e8f9; box-shadow:0 0 16px #67e8f955; }
.stButton button[kind="primary"] { border:0; min-height:3.2rem;
    background:linear-gradient(90deg,#7c3aed,#0e7490); box-shadow:0 8px 28px #7c3aed66; }

.page { min-height:390px; padding:2.2rem; border-radius:24px; font-size:1.4rem;
    line-height:2; overflow-wrap:anywhere; background:#ffffff0f;
    border:1px solid #ffffff24; backdrop-filter:blur(14px);
    box-shadow:0 24px 60px #00000055; }
.page .new { background:linear-gradient(90deg,#c4b5fd,#67e8f9); color:#0c0a24;
    font-weight:600; border-radius:8px; padding:3px 8px;
    box-decoration-break:clone; -webkit-box-decoration-break:clone; }
.page .empty { color:#9da0c8; }
.foot { text-align:center; color:#9da0c8; margin-top:2rem; font-size:.85rem; }
</style>
""", unsafe_allow_html=True)


# --------------------------------
# LOAD TRAINED FILES
# --------------------------------

@st.cache_resource
def load_files():
    with open("tokenizer.pkl", "rb") as file:
        tokenizer = pickle.load(file)
    with open("max_len.pkl", "rb") as file:
        max_len = pickle.load(file)
    model = tf.keras.models.load_model("rnn_model.h5")
    return tokenizer, max_len, model


tokenizer, max_len, model = load_files()


# --------------------------------
# PREDICTION FUNCTION
# --------------------------------

def predict_next_words(text, num_words):
    """Return only the newly predicted words."""
    new_words = []
    input_length = model.input_shape[1]

    for _ in range(num_words):
        token_list = tokenizer.texts_to_sequences([text])[0]
        token_list = pad_sequences([token_list], maxlen=input_length, padding="pre")
        predictions = model.predict(token_list, verbose=0)[0]
        word = tokenizer.index_word.get(int(np.argmax(predictions)), "")

        if not word:
            break

        new_words.append(word)
        text += " " + word

    return new_words


# --------------------------------
# STATE AND CALLBACKS
# --------------------------------

st.session_state.setdefault("sentence", "")
st.session_state.setdefault("result", None)


def use_starter(starter):
    st.session_state.sentence = starter
    st.session_state.result = None


def keep_text():
    text, words = st.session_state.result
    st.session_state.sentence = " ".join([text.rstrip(), *words])
    st.session_state.result = None


def clear_all():
    use_starter("")


# --------------------------------
# UI
# --------------------------------

st.markdown(
    '<h1 class="title">Finish my sentence</h1>'
    '<p class="intro">Start writing, and the model will suggest what comes next.</p>',
    unsafe_allow_html=True,
)

st.markdown(
    f'<div class="stats">'
    f'<div>Words in vocabulary<b>{len(tokenizer.word_index):,}</b></div>'
    f'<div>Context window, in words<b>{model.input_shape[1]}</b></div>'
    f'<div>Model parameters<b>{model.count_params():,}</b></div>'
    f'</div>',
    unsafe_allow_html=True,
)

left, right = st.columns([2, 3], gap="large")

with left:
    st.text_area("Your opening words", key="sentence", height=150,
                 placeholder="Machine learning is")

    starters = ["Machine learning is", "Deep learning can", "The future of"]
    for column, starter in zip(st.columns(3), starters):
        column.button(starter, on_click=use_starter, args=(starter,),
                      use_container_width=True)

    num_words = st.slider("Words to add", 1, 10, 3)

    if st.button("Continue writing", type="primary", use_container_width=True):
        text = st.session_state.sentence
        if not text.strip():
            st.session_state.result = None
            st.warning("Type a few words first, or pick a starter.")
        else:
            with st.spinner("Writing..."):
                st.session_state.result = (text, predict_next_words(text, num_words))

with right:
    result = st.session_state.result

    if result:
        text, words = result
        body = (f'{html.escape(text)} '
                f'<span class="new">{html.escape(" ".join(words))}</span>')
    else:
        body = '<span class="empty">Your continued sentence will appear here.</span>'

    st.markdown(f'<div class="page">{body}</div>', unsafe_allow_html=True)
    st.write("")

    if result and result[1]:
        keep, clear = st.columns(2)
        keep.button("Keep these words", on_click=keep_text, use_container_width=True)
        clear.button("Start over", on_click=clear_all, use_container_width=True)
    elif result:
        st.info("The model couldn't suggest a word. Try a different opening.")

st.markdown(
    '<p class="foot">Built with a recurrent neural network in TensorFlow and Keras.</p>',
    unsafe_allow_html=True,
)