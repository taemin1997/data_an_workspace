import os
import numpy as np
import pandas as pd
import streamlit as st

# ── 경로 고정 (터미널이 어디서 실행되든 항상 이 스크립트 위치 기준으로 raw 폴더 찾음) ──
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, '..', 'raw')

st.set_page_config(page_title="영화 추천 시스템", page_icon="🎬", layout="wide")


# ── 데이터 로딩 (캐싱: 한 번 불러오면 재실행 전까진 다시 안 읽음) ──
@st.cache_data
def data_load():
    movies = pd.read_csv(
        os.path.join(RAW_DIR, 'movies.dat'),
        delimiter='::', header=None, engine='python', encoding='ISO-8859-1',
        names=['MovieID', 'Title', 'Genres']
    )
    users = pd.read_csv(
        os.path.join(RAW_DIR, 'users.dat'),
        sep='::', engine='python', header=None,
        names=['UserID', 'Gender', 'Age', 'Occupation', 'Zip-code']
    )
    ratings = pd.read_csv(
        os.path.join(RAW_DIR, 'ratings.dat'),
        sep='::', engine='python', header=None,
        names=['UserID', 'MovieID', 'Rating', 'Timestamp']
    )
    return movies, users, ratings


@st.cache_data
def data_merge(movies, users, ratings):
    data = ratings.merge(users).merge(movies)
    recommendation_data = data[['UserID', 'MovieID', 'Rating']]
    return recommendation_data


@st.cache_data
def data_pivot_corr(recommendation_data):
    recommendation_pivot = recommendation_data.pivot(index='UserID', columns='MovieID', values='Rating')
    recommendation_pivot.fillna(0, inplace=True)
    return recommendation_pivot


def nearest_user(small_test_corr, user_id, n):
    return small_test_corr.loc[user_id].sort_values(ascending=False)[1:n + 1]


def movie_seen(recommendation_pivot, user_id):
    return recommendation_pivot.loc[user_id][recommendation_pivot.loc[user_id] > 0]


@st.cache_data
def get_corr_matrix(recommendation_pivot):
    # 이 계산이 제일 오래 걸리는 부분이라 따로 캐싱
    return recommendation_pivot.T.iloc[:500, :500].corr()


def recommend_movie(recommendation_pivot, small_test_corr, recommendation_data, movies, user_id, n):
    user_list = nearest_user(small_test_corr, user_id, n).index
    user_mv_list = recommendation_data[
        (recommendation_data.UserID.isin(user_list)) & (recommendation_data.Rating == 5)
    ]
    seen_list = movie_seen(recommendation_pivot, user_id)
    unseen_list = set(user_mv_list['MovieID']) - set(seen_list.index)
    return movies[movies['MovieID'].isin(unseen_list)].reset_index(drop=True)


# ── UI 시작 ──
st.title("🎬 영화 추천 시스템")
st.caption("비슷한 취향의 유저들이 5점 준 영화 중, 아직 안 본 영화를 추천해줘요")

with st.spinner("데이터 불러오는 중..."):
    movies, users, ratings = data_load()
    recommendation_data = data_merge(movies, users, ratings)
    recommendation_pivot = data_pivot_corr(recommendation_data)
    small_test_corr = get_corr_matrix(recommendation_pivot)

valid_ids = recommendation_pivot.index
min_id, max_id = int(valid_ids.min()), int(valid_ids.max())

# ── 입력 영역 (사이드바) ──
with st.sidebar:
    st.header("⚙️ 옵션")
    user_id = st.number_input(
        f"User ID 입력 ({min_id} ~ {max_id})",
        min_value=min_id, max_value=max_id, value=min_id, step=1
    )
    n = st.slider("유사 유저 수 (n)", min_value=1, max_value=20, value=2)
    run = st.button("🔍 추천 받기", use_container_width=True, type="primary")

# ── 결과 영역 ──
if run:
    if user_id not in small_test_corr.index:
        st.warning(f"User ID {user_id}는 유사도 계산 대상(상위 500명 유저)에 포함되지 않아요. 다른 ID로 시도해보세요.")
    else:
        with st.spinner("추천 계산 중..."):
            result = recommend_movie(
                recommendation_pivot, small_test_corr, recommendation_data, movies, user_id, n
            )

        # 이 유저가 이미 본(평점 매긴) 영화도 같이 보여주기
        seen = movie_seen(recommendation_pivot, user_id)

        col1, col2 = st.columns(2)
        col1.metric("추천 영화 수", len(result))
        col2.metric("이미 평가한 영화 수", len(seen))

        st.divider()

        if len(result) == 0:
            st.info("추천할 새 영화가 없어요. 유사 유저 수(n)를 늘려보세요.")
        else:
            st.subheader(f"User {user_id}님을 위한 추천 영화 {len(result)}편")
            for _, row in result.iterrows():
                with st.container(border=True):
                    c1, c2 = st.columns([4, 1])
                    c1.markdown(f"**{row['Title']}**")
                    c1.caption(row['Genres'].replace('|', ' · '))
else:
    st.info("왼쪽에서 User ID를 입력하고 '추천 받기' 버튼을 눌러주세요.")