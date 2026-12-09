import streamlit as st
from openai import OpenAI
from pydantic import BaseModel, Field
from typing import Literal, List, Optional
from PIL import Image
import base64
import io
import os

# --- CẤU HÌNH GIAO DIỆN ---
st.set_page_config(
    page_title="AI Fact-Checker Pro",
    page_icon="🛡️",
    layout="wide"
)

# Custom Styling cho giao diện hiện đại
st.markdown("""
    <style>
    .metric-box { background: #f0f2f6; border-radius: 10px; padding: 15px; text-align: center; }
    .badge { padding: 4px 10px; border-radius: 12px; font-size: 13px; font-weight: 600; display: inline-block; }
    .badge-correct { background-color: #d1fae5; color: #065f46; }
    .badge-false { background-color: #fee2e2; color: #991b1b; }
    .badge-misleading { background-color: #fef3c7; color: #92400e; }
    .badge-unverified { background-color: #e2e8f0; color: #334155; }
    </style>
""", unsafe_allow_html=True)

# --- KHAI BÁO CẤU TRÚC DỮ LIỆU PYDANTIC (CHUẨN HÓA ĐẦU RA 100%) ---
class ArgumentDetail(BaseModel):
    claim: str = Field(description="Luận điểm hoặc phát ngôn được trích xuất")
    verdict: Literal["Chính xác", "Sai lệch", "Gây hiểu lầm", "Thiếu căn cứ"]
    fallacy: Optional[str] = Field(description="Lỗi ngụy biện nếu có (ví dụ: Công kích cá nhân, Đánh tráo khái niệm...) hoặc 'Không có'")
    analysis: str = Field(description="Phân tích logic phản biện chi tiết")
    counter_evidence: str = Field(description="Dẫn chứng khoa học, thực tế đối trọng")

class AnalysisReport(BaseModel):
    topic: str = Field(description="Chủ đề chính ngắn gọn")
    domain: str = Field(description="Lĩnh vực: Chính trị, Y tế, Khoa học, Xã hội, v.v.")
    tone_and_intent: str = Field(description="Mục đích ngầm, giọng văn (khách quan, kích động, PR, thao túng...)")
    core_message: str = Field(description="Ý tưởng cốt lõi tác giả muốn truyền tải")
    trust_score: int = Field(description="Chỉ số tin cậy tổng thể từ 0 đến 100")
    arguments: List[ArgumentDetail]
    summary_verdict: str = Field(description="Đánh giá tổng kết nhanh dành cho độc giả")

# --- HÀM XỬ LÝ ẢNH SANG BASE64 ---
def encode_image(image: Image.Image):
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode('utf-8')

# --- KHỞI TẠO CLIENT ---
api_key = st.secrets["GEMINI_API_KEY"]
base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
with st.sidebar:
    st.title("⚙️ Cấu hình")
    if not api_key:
        api_key = st.text_input("Nhập GEMINI API Key:", type="password")
        st.markdown("[Lấy API key tại đây](https://generativelanguage.googleapis.com/v1beta/openai/)")
    st.info("💡 Đang chạy trên Engine: **gemini-4-hydrogen** có khả năng thẩm định logic chuyên sâu.")

# --- GIAO DIỆN CHÍNH ---
st.title("🛡️ Thẩm Định Thông Tin & Bóc Tách Luận Điểm Chuyên Sâu")
st.caption("Ứng dụng Trí tuệ Nhân tạo Flagship vào Phân tích Đa tầng và Kiểm chứng Sự thật")

col_left, col_right = st.columns([1, 1], gap="large")

# INPUT PANEL
with col_left:
    st.subheader("📥 Dữ liệu nạp vào")
    mode = st.radio("Định dạng:", ["📝 Văn bản", "🖼️ Hình ảnh"], horizontal=True)
    
    text_input = ""
    image_input = None
    
    if mode == "📝 Văn bản":
        text_input = st.text_area(
            "Nội dung cần phân tích:",
            height=280,
            placeholder="Dán bài viết báo chí, status Facebook, tin đồn, bài tranh luận..."
        )
    else:
        file = st.file_uploader("Tải lên hình ảnh:", type=["jpg", "png", "jpeg", "webp"])
        if file:
            image_input = Image.open(file)
            st.image(image_input, caption="Ảnh đầu vào", use_container_width=True)

    btn_run = st.button("🚀 Bắt đầu Thẩm định Chuyên sâu", type="primary", use_container_width=True)

# CORE PROCESSING & OUTPUT PANEL
with col_right:
    st.subheader("📊 Báo cáo Thẩm định")
    
    if btn_run:
        if not api_key:
            st.error("⚠️ Vui lòng cung cấp OpenAI API Key ở thanh bên trái!")
        elif mode == "📝 Văn bản" and not text_input.strip():
            st.warning("Vui lòng không để trống văn bản.")
        elif mode == "🖼️ Hình ảnh" and not image_input:
            st.warning("Vui lòng tải lên hình ảnh.")
        else:
            client = OpenAI(api_key=api_key, base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
            with st.spinner("🤖 Gemini đang bóc tách ngữ nghĩa, quét lỗi ngụy biện và kiểm chứng..."):
                try:
                    # Chuẩn bị nội dung gửi cho GPT-4o
                    messages = [
                        {
                            "role": "system",
                            "content": (
                                "Bạn là chuyên gia thẩm định dữ liệu, tư duy phản biện và fact-checker cấp cao. "
                                "Nhiệm vụ của bạn là phân tích sâu sắc, khách quan, bóc trần những lỗi ngụy biện, "
                                "thông tin sai lệch và chỉ ra mức độ tin cậy thực sự."
                            )
                        }
                    ]
                    
                    if mode == "📝 Văn bản":
                        messages.append({
                            "role": "user",
                            "content": f"Hãy phân tích và thẩm định nội dung sau:\n\n{text_input}"
                        })
                    else:
                        base64_img = encode_image(image_input)
                        messages.append({
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Hãy đọc kỹ toàn bộ chữ/infographic trong ảnh này và tiến hành thẩm định chi tiết:"},
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_img}", "detail": "high"}}
                            ]
                        })

                    # GỌI API VỚI STRUCTURED OUTPUTS (TUYỆT ĐỐI CHUẨN XÁC VỀ TYPE)
                    completion = client.beta.chat.completions.parse(
                        model="gemini-4-hydrogen",
                        messages=messages,
                        response_format=AnalysisReport,
                    )
                    
                    report: AnalysisReport = completion.choices[0].message.parsed

                    # 1. Dashboard tổng quan
                    m1, m2 = st.columns(2)
                    with m1:
                        st.markdown(f"**Chủ đề:** {report.topic}")
                        st.caption(f"Lĩnh vực: *{report.domain}*")
                    with m2:
                        st.markdown(f"**Điểm Tin Cậy Tổng Thể:**")
                        st.progress(report.trust_score / 100)
                        st.markdown(f"**{report.trust_score}/100**")

                    st.info(f"**Giọng điệu & Ý đồ:** {report.tone_and_intent}")

                    # 2. Ý tưởng cốt lõi
                    with st.container(border=True):
                        st.markdown("**💡 Ý tưởng Cốt lõi (Core Message):**")
                        st.write(report.core_message)

                    # 3. Phân tích chi tiết từng luận điểm
                    st.markdown("#### ⚖️ Bóc tách & Kiểm chứng Luận điểm")
                    
                    for idx, item in enumerate(report.arguments):
                        # Gán nhãn màu sắc
                        badge_class = {
                            "Chính xác": "badge-correct",
                            "Sai lệch": "badge-false",
                            "Gây hiểu lầm": "badge-misleading",
                            "Thiếu căn cứ": "badge-unverified"
                        }.get(item.verdict, "badge-unverified")

                        with st.expander(f"#{idx+1}: {item.claim[:65]}...", expanded=True):
                            st.markdown(f"**Phát ngôn/Luận điểm:** *\"{item.claim}\"*")
                            st.markdown(f'**Thẩm định:** <span class="badge {badge_class}">{item.verdict}</span>', unsafe_allow_html=True)
                            
                            if item.fallacy and item.fallacy.lower() != "không có":
                                st.warning(f"⚠️ **Phát hiện Ngụy biện Logic:** {item.fallacy}")
                                
                            st.markdown(f"**Phân tích logic:** {item.analysis}")
                            st.markdown(f"**Đối chứng & Sự thật:** _{item.counter_evidence}_")

                    # 4. Kết luận chung
                    st.success(f"**Kết luận nhanh:** {report.summary_verdict}")

                except Exception as e:
                    st.error(f"Lỗi phân tích: {str(e)}")
    else:
        st.write("👈 Hãy nhập dữ liệu vào cột bên trái và bấm **Bắt đầu Thẩm định**.")