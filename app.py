import os
import zipfile
import fitz  # PyMuPDF
import cv2
import numpy as np
import moviepy.editor as mp
import gradio as gr

def advanced_manhwa_cropper(img_path, output_path):
    img = cv2.imread(img_path)
    if img is None: return img_path
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh_white = cv2.threshold(blur, 245, 255, cv2.THRESH_BINARY_INV)
    _, thresh_black = cv2.threshold(blur, 10, 255, cv2.THRESH_BINARY)
    thresh = cv2.bitwise_or(thresh_white, thresh_black)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        all_boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 150]
        if all_boxes:
            x_min = min([box[0] for box in all_boxes])
            y_min = min([box[1] for box in all_boxes])
            x_max = max([box[0] + box[2] for box in all_boxes])
            y_max = max([box[1] + box[3] for box in all_boxes])
            h, w, _ = img.shape
            img = img[max(0, y_min-5):min(h, y_max+5), max(0, x_min-5):min(w, x_max+5)]
    cv2.imwrite(output_path, img)
    return output_path

def process_manhwa_tool(upload_type, files, duration, black_frame):
    if not files: return None, None, "الرجاء رفع ملفات أولاً!"
    output_dir = "manhwa_output"
    images_dir = os.path.join(output_dir, "extracted_panels")
    os.makedirs(images_dir, exist_ok=True)
    extracted_images = []
    
    file_list = files if isinstance(files, list) else [files]
    img_id = 0
    
    if "فيديو" in upload_type or "Video" in upload_type:
        cam = cv2.VideoCapture(file_list[0].name)
        fps = cam.get(cv2.CAP_PROP_FPS) or 24
        interval = int(fps * 1.5)
        count = 0
        while True:
            ret, frame = cam.read()
            if not ret: break
            if count % interval == 0:
                img_path = os.path.join(images_dir, f"frame_{img_id:04d}.png")
                cv2.imwrite(img_path, frame)
                extracted_images.append(img_path)
                img_id += 1
            count += 1
        cam.release()
    else:
        for f in sorted(file_list, key=lambda x: x.name):
            if f.name.lower().endswith('.pdf'):
                doc = fitz.open(f.name)
                for page_num in range(len(doc)):
                    page = doc.load_page(page_num)
                    pix = page.get_pixmap(dpi=150)
                    img_path = os.path.join(images_dir, f"pdf_{img_id:04d}.png")
                    pix.save(img_path)
                    extracted_images.append(img_path)
                    img_id += 1
            else:
                img_path = os.path.join(images_dir, f"img_{img_id:04d}.png")
                img = cv2.imread(f.name)
                cv2.imwrite(img_path, img)
                extracted_images.append(img_path)
                img_id += 1

    cropped_images = []
    for idx, img_p in enumerate(extracted_images):
        crop_path = os.path.join(images_dir, f"cropped_{idx:04d}.png")
        advanced_manhwa_cropper(img_p, crop_path)
        cropped_images.append(crop_path)

    zip_path = os.path.join(output_dir, "manhwa_panels_clean.zip")
    with zipfile.ZipFile(zip_path, 'w') as zipf:
        for c_img in cropped_images:
            zipf.write(c_img, os.path.basename(c_img))

    clips = []
    black_clip = mp.ColorClip(size=(1080, 1920), color=(0,0,0), duration=0.5) if black_frame else None
    for c_img in cropped_images:
        img_clip = mp.ImageClip(c_img).set_duration(duration).set_fps(24).resize(height=1920)
        if img_clip.w > 1080: img_clip = img_clip.resize(width=1080)
        container = mp.CompositeVideoClip([mp.ColorClip(size=(1080, 1920), color=(0,0,0), duration=duration), img_clip.set_position("center")])
        clips.append(container)
        if black_clip: clips.append(black_clip)
            
    video_path = os.path.join(output_dir, "manhwa_clean_batch.mp4")
    mp.concatenate_videoclips(clips, method="compose").write_videofile(video_path, fps=24, codec="libx264", audio=False)
    return video_path, zip_path, "💥 تم التجميع والقص بنجاح!"

with gr.Blocks(theme=gr.themes.Soft(primary_hue="orange", font=[gr.themes.GoogleFont("Cairo"), "sans-serif"])) as demo:
    gr.Markdown("<center><h1>🎬 أداة مُلخص المانهوا الثابتة</h1></center>")
    upload_choice = gr.Radio(["فيديو تسجيل شاشة / Video", "ملف الفصل أو PDF / Chapter File", "لقطات شاشة / Screenshots"], label="1. اختر نوع الملف", value="لقطات شاشة / Screenshots")
    file_input = gr.File(file_count="multiple", label="2. ارفع ملفاتك هنا")
    num_duration = gr.Slider(minimum=1, maximum=10, value=3, step=1, label="مدة عرض الصورة (ثواني)")
    black_toggle = gr.Checkbox(value=True, label="إضافة إطار أسود انتقالي")
    process_btn = gr.Button("🚀 ابدأ المعالجة فوراً", variant="primary")
    status_out = gr.Textbox(label="حالة المعالجة")
    with gr.Row():
        video_out = gr.Video(label="🎞️ الفيديو النهائي")
        file_out = gr.File(label="📦 حزمة الصور (ZIP)")
    process_btn.click(process_manhwa_tool, [upload_choice, file_input, num_duration, black_toggle], [video_out, file_out, status_out])

# تشغيل الأداة على السيرفر الخارجي ليناسب منصات الاستضافة الثابتة
demo.launch(server_name="0.0.0.0", server_port=10000)

