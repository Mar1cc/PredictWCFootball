import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model
import os

# ==========================================
# 1. CẤU HÌNH TRANG WEB
# ==========================================
st.set_page_config(page_title="Dự Đoán WC26 - EA SPORTS FC", page_icon="⚽", layout="wide")

st.title("⚽ HỆ THỐNG DỰ ĐOÁN WC26 - EA SPORTS FC 26 ⚽")
st.caption("📌 **Chú thích:** Dữ liệu phong độ lịch sử và chỉ số đội hình EA FC 26 được thu thập và cập nhật mới nhất tính đến ngày **01/06/2026**.")

st.warning("⚠️ **Lưu ý quan trọng:** Hệ thống này là sản phẩm thực nghiệm thuộc Đồ án môn học, chỉ phục vụ mục đích học tập và nghiên cứu ứng dụng mô hình Deep Learning. Tuyệt đối không sử dụng cho mục đích cá cược hay thương mại dưới mọi hình thức.")
st.markdown("---")

WC26_RANKS = {
    'France': 1, 'Spain': 2, 'Argentina': 3, 'England': 4, 'Portugal': 5, 
    'Brazil': 6, 'Netherlands': 7, 'Morocco': 8, 'Belgium': 9, 'Germany': 10, 
    'Croatia': 11, 'Colombia': 12, 'Senegal': 13, 'Mexico': 14, 'USA': 15, 
    'Uruguay': 16, 'Japan': 17, 'Switzerland': 18, 'Iran': 19, 'Turkey': 20, 
    'Ecuador': 21, 'Austria': 22, 'South Korea': 23, 'Australia': 24, 'Algeria': 25, 
    'Egypt': 26, 'Canada': 27, 'Norway': 28, 'Panama': 29, 'Ivory Coast': 30, 
    'Sweden': 31, 'Paraguay': 32, 'Czech Republic': 33, 'Scotland': 34, 'Tunisia': 35, 
    'DR Congo': 36, 'Uzbekistan': 37, 'Qatar': 38, 'Iraq': 39, 'South Africa': 40, 
    'Saudi Arabia': 41, 'Jordan': 42, 'Bosnia and Herzegovina': 43, 'Cabo Verde': 44, 
    'Ghana': 45, 'Curacao': 46, 'Haiti': 47, 'New Zealand': 48
}
TEAM_NAMES = sorted(list(WC26_RANKS.keys()))

# ==========================================
# 2. NẠP DỮ LIỆU ĐỒNG BỘ & MÔ HÌNH
# ==========================================
@st.cache_resource
def load_ai_core():
    model = load_model('wc26_model.keras')
    scaler = joblib.load('scaler.pkl')
    team_stats = joblib.load('team_stats.pkl')
    squad_stats = pd.read_csv('squad_stats.csv')
    real_players = pd.read_csv('merged_real_players.csv') 
    
    # Nạp Ngưỡng Hòa Tối Ưu (Grid Search) từ Kaggle
    if os.path.exists('threshold.pkl'):
        optimal_threshold = joblib.load('threshold.pkl')
    else:
        optimal_threshold = 0.33 # Giá trị dự phòng nếu quên tải file
        
    return model, scaler, team_stats, squad_stats, real_players, optimal_threshold

try:
    model, scaler, team_stats, squad_stats, real_players, optimal_threshold = load_ai_core()
except Exception as e:
    st.error("🚨 Lỗi nạp dữ liệu! Hãy đảm bảo đã bổ sung đủ 6 file (wc26_model.keras, scaler.pkl, team_stats.pkl, squad_stats.csv, merged_real_players.csv, threshold.pkl) vào thư mục dự án.")
    st.stop()

def get_team_info(team):
    if team in team_stats and len(team_stats[team]) > 0:
        atk = np.nanmean([s[0] for s in team_stats[team]])
        dfn = np.nanmean([s[1] for s in team_stats[team]])
    else:
        atk, dfn = 0.0, 0.0
        
    sq_row = squad_stats[squad_stats['Nation'] == team]
    if not sq_row.empty:
        sq = sq_row['squad_rating'].values[0]
        st_count = sq_row['star_count'].values[0]
    else:
        sq, st_count = 70.0, 0
        
    rank = WC26_RANKS.get(team, 50)
    return atk, dfn, sq, st_count, rank

def get_scouting_report(team_name):
    team_df = real_players[real_players['Nation'].str.lower() == team_name.lower()].copy()
    if team_df.empty:
        return pd.DataFrame(columns=["Cầu Thủ", "Tuổi", "Câu Lạc Bộ", "OVR", "Phân Loại"])
    
    team_df = team_df.sort_values(by='Mock_OVR', ascending=False).reset_index(drop=True)
    
    report_list = []
    for _, row in team_df.iterrows():
        ovr = float(row['Mock_OVR'])
        if ovr >= 80:
            star_label = "🌟 SIÊU SAO"
        elif ovr >= 75:
            star_label = "🔥 Chủ lực"
        else:
            star_label = "Dự bị / Trẻ"
            
        age = int(row['age']) if pd.notna(row.get('age')) else "N/A"
        club = row.get('club_name') if pd.notna(row.get('club_name')) else "Tự do"
            
        report_list.append({
            "Cầu Thủ": row['Player'],
            "Tuổi": age,
            "Câu Lạc Bộ": club,
            "OVR": f"{ovr:.1f}",
            "Phân Loại": star_label
        })
    return pd.DataFrame(report_list)

# ==========================================
# 3. GIAO DIỆN CHỌN ĐỘI BÓNG ĐỐI KHÁNG
# ==========================================
spacer_left, col_team1, col_team2, spacer_right = st.columns([1, 2, 2, 1])

with col_team1:
    st.subheader("ĐỘI 1 (Sân Nhà)")
    team_A = st.selectbox("Chọn Đội 1", options=TEAM_NAMES, index=TEAM_NAMES.index("Ecuador"))
    A_atk, A_def, A_sq, A_st, A_rank = get_team_info(team_A)
    st.caption(f"Hạng: **{A_rank}** | OVR: **{A_sq:.1f}** | Sao: **{A_st}**")

with col_team2:
    st.subheader("ĐỘI 2 (Sân Khách)")
    team_B = st.selectbox("Chọn Đội 2", options=TEAM_NAMES, index=TEAM_NAMES.index("Algeria"))
    B_atk, B_def, B_sq, B_st, B_rank = get_team_info(team_B)
    st.caption(f"Hạng: **{B_rank}** | OVR: **{B_sq:.1f}** | Sao: **{B_st}**")

if team_A == team_B:
    st.warning("⚠️ Vui lòng chọn 2 đội khác nhau!")

st.divider()

# ==========================================
# 4. XỬ LÝ DỰ ĐOÁN TỪ MẠNG NƠ-RON
# ==========================================
if st.button("🔥 CHỐT KÈO & DỰ ĐOÁN", use_container_width=True) and team_A != team_B:
    with st.spinner("AI đang phân tích ma trận dữ liệu chiến thuật..."):
        
        atk_diff = np.nan_to_num(A_atk - B_atk)
        def_diff = np.nan_to_num(A_def - B_def)
        rank_diff = B_rank - A_rank
        sq_diff = A_sq - B_sq
        st_diff = A_st - B_st
        features = ['atk_diff', 'def_diff', 'rank_diff', 'squad_diff', 'star_diff']
        
        inp_AB = pd.DataFrame([[atk_diff, def_diff, rank_diff, sq_diff, st_diff]], columns=features)
        X_input_AB = scaler.transform(inp_AB)
        p_AB = model(X_input_AB, training=False).numpy()[0]
        
        inp_BA = pd.DataFrame([[-atk_diff, -def_diff, -rank_diff, -sq_diff, -st_diff]], columns=features)
        X_input_BA = scaler.transform(inp_BA)
        p_BA = model(X_input_BA, training=False).numpy()[0]
        
        # Trung bình cộng xác suất (Phản chiếu đối xứng TTA)
        final_A_win = (p_AB[2] + p_BA[0]) / 2 
        final_Draw = (p_AB[1] + p_BA[1]) / 2 
        final_B_win = (p_AB[0] + p_BA[2]) / 2 
        
        st.success(f"Phân tích hoàn tất trận đấu: {team_A} vs {team_B}")
        
        # ==========================================
        # ĐỊNH DẠNG LAYOUT THÀNH 3 CỘT PHẲNG
        # ==========================================
        col_rank, col_predict, col_result = st.columns([1.2, 1.5, 1.2])
        
        # CỘT 1: BẢNG XẾP HẠNG
        with col_rank:
            st.markdown("### 🏆 Bảng Xếp Hạng FIFA")
            df_ranks = pd.DataFrame(list(WC26_RANKS.items()), columns=['Đội Tuyển', 'Hạng FIFA']).sort_values('Hạng FIFA')
            
            def highlight_row(row):
                if row['Đội Tuyển'] == team_A:
                    return ['background-color: rgba(214, 160, 0, 0.15); color: #FACC15; font-weight: bold'] * 2
                elif row['Đội Tuyển'] == team_B:
                    return ['background-color: rgba(16, 185, 129, 0.15); color: #10B981; font-weight: bold'] * 2
                return [''] * 2
            
            st.dataframe(
                df_ranks.style.apply(highlight_row, axis=1),
                use_container_width=True, 
                height=320, 
                hide_index=True
            )
            
        # CỘT 2: THANH TIẾN TRÌNH XÁC SUẤT
        with col_predict:
            st.markdown("### 📊 Tỉ lệ chiến thắng")
            st.write(f"📈 **{team_A}:** {final_A_win * 100:.1f}%")
            st.progress(float(final_A_win))
            
            st.write(f"➖ **Hòa:** {final_Draw * 100:.1f}%")
            st.progress(float(final_Draw))
            
            st.write(f"📉 **{team_B}:** {final_B_win * 100:.1f}%")
            st.progress(float(final_B_win))
            
            st.info(f"🔹 **Chênh lệch OVR:** {abs(A_sq - B_sq):.1f} điểm | **Chênh lệch Hạng:** {abs(A_rank - B_rank)} bậc")

        # CỘT 3: KHUNG KẾT LUẬN CHỐT KÈO (ĐỌC ĐỘNG TỪ FILE KAGGLE)
        with col_result:
            st.markdown("### 🎯 Kết Quả AI")
            
            # LÕI QUYẾT ĐỊNH THÔNG MINH SỬ DỤNG NGƯỠNG ĐỘNG
            if final_Draw >= optimal_threshold:
                best_outcome = "HÒA"
            elif final_A_win > final_B_win:
                best_outcome = f"{team_A} THẮNG"
            else:
                best_outcome = f"{team_B} THẮNG"
            
            st.markdown(
                f"""
                <div style="background-color: #111516; padding: 38px 20px; border-radius: 12px; text-align: center; border: 2px solid #D6A000; box-shadow: 0 0 15px rgba(214, 160, 0, 0.2); margin-top: 20px;">
                    <h6 style="color: #A0AEC0; margin-bottom: 5px; font-weight: bold; letter-spacing: 1.5px; text-transform: uppercase;">MÔ HÌNH CHỌN</h6>
                    <h2 style="color: #FACC15; margin-top: 0px; font-size: 30px; font-weight: 900; text-shadow: 0px 0px 8px rgba(250, 204, 21, 0.4);">{best_outcome}</h2>
                </div>
                """, 
                unsafe_allow_html=True
            )
            st.caption(f"*(AI đang dùng Ngưỡng kích hoạt Hòa tự động: **{optimal_threshold * 100:.1f}%**)*")
            
        st.divider()
        
        # ==========================================
        # 5. PHÂN HỆ SCOUTING TRÍCH XUẤT HỒ SƠ LỰC LƯỢNG
        # ==========================================
        st.markdown("## 🔍 TRÍCH XUẤT HỒ SƠ LỰC LƯỢNG CHUẨN WORLDCUP 2026")
        col_scout_A, col_scout_B = st.columns(2)
        
        with col_scout_A:
            st.markdown(f"### <span style='color:#FACC15'>📋 Đội hình {team_A.upper()}</span>", unsafe_allow_html=True)
            df_report_A = get_scouting_report(team_A)
            st.dataframe(df_report_A, use_container_width=True, height=380, hide_index=True)
            
        with col_scout_B:
            st.markdown(f"### <span style='color:#10B981'>📋 Đội hình {team_B.upper()}</span>", unsafe_allow_html=True)
            df_report_B = get_scouting_report(team_B)
            st.dataframe(df_report_B, use_container_width=True, height=380, hide_index=True)