export interface PageMeta {
  page_number: number;
  width: number;
  height: number;
  rotation: number;
}

export interface OptimizeStats {
  size_before: number;
  size_after: number;
  saved_bytes: number;
  saved_percent: number;
}

export interface FileVersion {
  file_id: string;
  page_count: number;
  pages: PageMeta[];
  size_bytes: number;
  is_scanned_hint: boolean;
  forms_count?: number;
  is_encrypted?: boolean;
  optimize_stats?: OptimizeStats;
  redactions_count?: number;
  parent_id?: string | null;
  op?: string | null;
  converted_from?: string | null;
}

export type ToolTabId =
  | 'view'
  | 'text'
  | 'images'
  | 'pages'
  | 'annotate'
  | 'forms'
  | 'links'
  | 'security'
  | 'optimize'
  | 'ocr'
  | 'translate'
  | 'more';

export interface ToolTabDef {
  id: ToolTabId;
  label: string;
  active: boolean;
  description: string;
}

export const TOOL_TABS: ToolTabDef[] = [
  { id: 'view', label: 'View', active: true, description: 'Zoom, fit modes, rotation, and text search' },
  { id: 'text', label: 'Text', active: true, description: 'Search & replace, click-to-edit, textboxes, extraction, and tables' },
  { id: 'images', label: 'Images', active: true, description: 'Insert, replace, delete, extract images, and export pages' },
  { id: 'pages', label: 'Pages', active: true, description: 'Add, delete, reorder, rotate, crop, merge, split, insert, numbering, N-up' },
  { id: 'annotate', label: 'Annotate', active: true, description: 'Highlights, shapes, notes, stamps, ink, attachments, and watermarks' },
  { id: 'forms', label: 'Forms', active: true, description: 'Detect, fill, create, and flatten AcroForm fields' },
  { id: 'links', label: 'Links', active: true, description: 'Manage hyperlinks and bookmarks/TOC' },
  { id: 'security', label: 'Security', active: true, description: 'AES-256 passwords, permissions, redaction, scrub, and metadata/XMP' },
  { id: 'optimize', label: 'Optimize', active: true, description: 'Compress, subset fonts, clean contents, and remove embedded files' },
  { id: 'ocr', label: 'OCR', active: true, description: 'Tesseract OCR (English/Hindi) to searchable PDF or text' },
  { id: 'translate', label: 'Translate', active: true, description: 'AI document translation with multi-script Noto fonts and RTL support' },
  { id: 'more', label: 'More', active: true, description: 'Embedded files, OCG layers, HTML/Markdown to PDF, and PDF diff' },
];

export type ZoomMode = 'custom' | 'fit-width' | 'fit-page';

export interface NormalizedRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface PageSearchResult {
  pageNumber: number;
  matches: NormalizedRect[];
}

export interface CropBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface ToastState {
  id: number;
  message: string;
  severity: 'success' | 'info' | 'warning' | 'error';
}

export interface TextBlockItem {
  block_id: string;
  page: number;
  bbox: NormalizedRect;
  text: string;
  font: string;
  size: number;
  color: string;
  align?: string;
}

export interface PdfTableItem {
  page: number;
  table_index: number;
  rows: string[][];
}

export interface PdfImageItem {
  page: number;
  index: number;
  xref: number;
  width: number;
  height: number;
  bbox: NormalizedRect;
}

export type TextExtractFormat = 'plain' | 'blocks' | 'words' | 'html' | 'json';

export interface ImagePlacementDraft {
  assetId: string;
  previewUrl: string;
  page: number;
  box: NormalizedRect;
}

export interface TextOverlayPreviewDraft {
  text: string;
  font: string;
  fontFamily: string;
  size: number;
  color: string;
  align: string;
  rtl?: boolean;
}

export interface AnnotationItem {
  xref: number;
  page: number;
  type: string;
  raw_type: string;
  content: string;
  rect: NormalizedRect;
  color: string;
  opacity: number;
}

export interface PageLabelItem {
  start_page: number;
  style: string;
  prefix: string;
  first_num: number;
}

export interface FormFieldItem {
  page: number;
  xref: number;
  field_name: string;
  field_type: 'text' | 'checkbox' | 'radio' | 'combobox' | 'listbox' | 'button' | 'unknown';
  value: string | boolean;
  options: string[];
  rect: NormalizedRect;
  read_only: boolean;
  on_state?: string | null;
}

export interface PdfLinkItem {
  page: number;
  index: number;
  kind: 'uri' | 'goto' | 'other';
  uri: string;
  target_page: number | null;
  rect: NormalizedRect;
}

export interface TocEntryItem {
  level: number;
  title: string;
  page: number;
}

export interface PdfMetadataResponse {
  metadata: {
    title: string;
    author: string;
    subject: string;
    keywords: string;
    creator: string;
    producer: string;
  };
  xmp: string;
}

export interface EmbeddedFileItem {
  name: string;
  filename: string;
  size: number;
  desc: string;
}

export interface OcgLayerItem {
  number: number;
  text: string;
  on: boolean;
  locked: boolean;
}

export interface OcrJobStatus {
  job_id: string;
  file_id: string;
  language: string;
  output_mode: string;
  dpi: number;
  status: 'running' | 'completed' | 'failed';
  processed_pages: number;
  total_pages: number;
  progress_percent: number;
  result_file_id?: string | null;
  result_metadata?: FileVersion | null;
  extracted_text?: string | null;
  error?: string | null;
  warning: string;
}

export interface CompareDiffPage {
  page: number;
  has_changes: boolean;
  diff_lines: string[];
}

export interface CompareResult {
  pages_a: number;
  pages_b: number;
  changed_pages: number;
  diffs: CompareDiffPage[];
}

export interface FontOption {
  id: string;
  label: string;
  family: string;
  css_family: string;
  category: string;
  scripts: string[];
  rtl: boolean;
  sample_text: string;
  available: boolean;
  file_url: string;
}

export interface LanguageOption {
  code: string;
  name: string;
  native_name: string;
  font_id: string;
  rtl: boolean;
}

export interface FontsCatalogResponse {
  fonts: FontOption[];
  languages: LanguageOption[];
}

export interface AiStatusResponse {
  configured: boolean;
  provider: string;
  model: string;
  consent_notice: string;
  max_pages: number;
  message?: string | null;
  languages: LanguageOption[];
}

export interface TranslatePreviewItem {
  block_id: string;
  page: number;
  original_text: string;
  translated_text: string;
  font_id: string;
  rtl: boolean;
}

export interface TranslateJobStatus {
  job_id: string;
  file_id: string;
  target_language: string;
  scope: string;
  mode: string;
  status: 'running' | 'completed' | 'cancelled' | 'failed';
  progress: number;
  completed_batches: number;
  total_batches: number;
  total_pages: number;
  result_file_id?: string | null;
  result_metadata?: FileVersion | null;
  error?: string | null;
  consent_notice: string;
}

export interface ChatToolProposal {
  tool_id: string;
  tool_name: string;
  summary: string;
  args: Record<string, unknown>;
  requires_confirmation: boolean;
  status?: 'pending' | 'applied' | 'cancelled' | 'failed';
}

export interface ChatMessageItem {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  streaming?: boolean;
  error?: string | null;
  references?: number[];
  toolProposal?: ChatToolProposal | null;
}

export type WorkspaceMode = 'pdf' | 'image' | 'image-tools' | 'photo-studio';
export type ImageToolsTabId = 'compress' | 'resize-crop' | 'convert' | 'batch';
export type PhotoStudioTabId =
  | 'enhance'
  | 'background'
  | 'face'
  | 'retouch'
  | 'passport'
  | 'privacy'
  | 'restore'
  | 'creative'
  | 'batch';

export interface ImageToolsItem {
  image_id: string;
  ext: string;
  mime_type: string;
  width: number;
  height: number;
  size_bytes: number;
  mode: string;
  has_alpha: boolean;
  source_format?: string;
  is_animated?: boolean;
  frame_count?: number;
  original_size_bytes: number;
  display_name?: string;
  parent_id?: string | null;
  op?: string | null;
}

export interface ImageToolsTransformState {
  crop_box: { x: number; y: number; width: number; height: number } | null;
  crop_unit: 'norm' | 'px';
  rotate_deg: number;
  straighten_deg: number;
  flip_h: boolean;
  flip_v: boolean;
  resize_mode: 'none' | 'exact' | 'percent' | 'longest_side' | 'shortest_side';
  resize_width: number | '';
  resize_height: number | '';
  resize_percent: number;
  longest_side: number | '';
  shortest_side: number | '';
  lock_aspect: boolean;
  fit_mode: 'contain' | 'cover' | 'stretch';
  bg_color: string;
  resample: 'lanczos' | 'bicubic' | 'bilinear' | 'nearest';
  sharpen: number;
  dpi: number | '';
}

export interface ImageToolsCompressState {
  mode: 'target' | 'quality' | 'preset' | 'lossless';
  range_mode: 'under' | 'between';
  target_unit: 'KB' | 'MB';
  target_max_val: number;
  target_min_val: number;
  quality: number;
  preset: 'web' | 'email' | 'whatsapp' | 'print' | 'thumbnail';
  min_quality: number;
  subsampling: '4:2:0' | '4:2:2' | '4:4:4';
  progressive: boolean;
  optimize: boolean;
  strip_exif: boolean;
  max_longest_side: number | '';
  png_dither: boolean;
  oxipng_optimize: boolean;
  pad_to_min: boolean;
  output_format: 'auto' | 'jpg' | 'jpeg' | 'png' | 'webp' | 'avif' | 'bmp' | 'tiff' | 'gif';
}

export interface ImageToolsTelemetry {
  original_width: number;
  original_height: number;
  width: number;
  height: number;
  original_size_bytes: number;
  size_bytes: number;
  saved_percent: number;
  quality_used: number;
  ssim: number;
  psnr: number;
  upscaled: boolean;
  blur_warning: boolean;
  suggest_lossy_format: string | null;
  target_met: boolean;
  padded_to_min: boolean;
  warnings: string[];
  note: string;
  ext: string;
}

export interface ImageToolsPreviewResult extends ImageToolsTelemetry {
  preview_data_url: string;
}

export interface ImageToolsProcessResult extends ImageToolsItem, ImageToolsTelemetry {
  download_url: string;
  signed_download_url?: string;
}

export interface ImageToolsCustomPreset {
  id: string;
  name: string;
  width: number;
  height: number;
  dpi?: number;
  targetKb?: number;
}

export interface ImageVersion {
  image_id: string;
  ext: string;
  mime_type: string;
  width: number;
  height: number;
  size_bytes: number;
  mode: string;
  has_alpha: boolean;
  parent_id?: string | null;
  op?: string | null;
  disclaimer?: string;
}

export interface ImageOcrBox {
  box_id: string;
  text: string;
  confidence: number;
  bbox_px: { x: number; y: number; width: number; height: number };
  bbox: NormalizedRect;
  color: string;
  bg_color: string;
  font_id: string;
  font_size_est: number;
  rtl: boolean;
}

export interface ImageCanvasLayer {
  id: string;
  kind: 'text' | 'rect' | 'circle' | 'line' | 'arrow' | 'sticker';
  x: number;
  y: number;
  width: number;
  height: number;
  rotation: number;
  color: string;
  fill_color?: string;
  stroke_width?: number;
  points?: number[];
  text?: string;
  font_id?: string;
  font_size?: number;
  bold?: boolean;
  italic?: boolean;
  outline_color?: string;
  outline_width?: number;
  shadow?: boolean;
  rtl?: boolean;
  sticker_id?: string;
}

export interface ImageTranslatePreviewItem {
  box_id: string;
  original_text: string;
  translated_text: string;
  bbox: NormalizedRect;
  color: string;
  font_id: string;
  rtl: boolean;
}

export interface PhotoStudioModelSpec {
  id: string;
  name: string;
  category: string;
  part: 'A' | 'B' | 'C';
  version: string;
  filename: string;
  size_mb: number;
  license_name: string;
  commercial_ok: boolean;
  license_note: string;
  downloaded: boolean;
  disk_bytes: number;
  loaded_in_memory: boolean;
  download_status: {
    status: string;
    percent: number;
    downloaded_bytes?: number;
    total_bytes?: number;
    error?: string | null;
  };
}

export interface PhotoStudioHardwareInfo {
  device: string;
  device_label: string;
  torch_device: string | null;
  onnx_providers: string[];
  ncnn_binary: string | null;
  cpu_count: number;
  loaded_models: string[];
  idle_unload_seconds: number;
}

export interface PhotoStudioInfoResponse {
  hardware: PhotoStudioHardwareInfo;
  provider: string;
  models: PhotoStudioModelSpec[];
  queue: { queued: number; running: number; max_concurrent_workers: number };
  max_file_size_bytes: number;
  max_pixels: number;
  max_output_dim_px: number;
  retention_mode: string;
  disclaimer: string;
  ai_note: string;
}

export interface PhotoStudioEnhanceState {
  denoise: number;
  deblur: number;
  low_light: number;
  dehaze: number;
  auto_tone: boolean;
  white_balance: number;
  exposure: number;
  shadows: number;
  highlights: number;
  vibrance: number;
  upscale_scale: 1 | 2 | 4;
  tile_size: number;
  max_longest_side: number;
  grain_match: number;
}

export interface PhotoStudioBackgroundState {
  action: 'remove' | 'replace' | 'enhance_bg';
  model_id: 'rembg_isnet' | 'birefnet_general';
  feather: number;
  shift_edge: number;
  hair_detail: number;
  halo_cleanup: number;
  replace_mode: 'transparent' | 'solid' | 'gradient' | 'image' | 'blur';
  color: string;
  gradient_start: string;
  gradient_end: string;
  bg_image_id: string | null;
  blur_strength: number;
  bg_denoise: number;
  bg_dehaze: number;
  bg_auto_tone: boolean;
  bg_exposure: number;
}

export interface PhotoStudioResultItem extends ImageToolsItem {
  ai_enhanced?: boolean;
  ai_note?: string | null;
  download_url?: string;
  signed_download_url?: string;
  meta?: Record<string, unknown>;
}

export interface PhotoStudioJobStatus {
  job_id: string;
  op: string;
  image_id: string;
  status: 'queued' | 'running' | 'done' | 'error' | 'cancelled';
  progress: number;
  stage: string;
  estimated_seconds: number;
  device: string;
  result?: PhotoStudioResultItem | null;
  error?: { code: string; message: string; details?: Record<string, unknown> } | null;
}

export interface PhotoDistractionSuggestion {
  id: string;
  x: number;
  y: number;
  width: number;
  height: number;
  area_px: number;
}

export interface PhotoFaceDetection {
  face_id: string;
  index: number;
  bbox: NormalizedRect;
  landmarks: {
    left_eye: [number, number];
    right_eye: [number, number];
    left_eye_radius?: number;
    right_eye_radius?: number;
    nose_tip: [number, number];
    mouth_left: [number, number];
    mouth_right: [number, number];
    chin: [number, number];
    mouth_box?: NormalizedRect;
  };
}

export interface PhotoStudioFaceState {
  action: 'restore' | 'headshot_crop' | 'polish' | 'combined';
  selected_face_indices: number[];
  restore_method: 'codeformer' | 'gfpgan_v1_4';
  fidelity: number;
  strength: number;
  stronger_mode: boolean;
  upscale_background: boolean;
  upscale_scale: 2 | 4;
  crop_preset: 'square' | '4:5' | 'profile' | 'linkedin';
  headroom: number;
  level_eyes: boolean;
  red_eye: number;
  eye_brighten: number;
  teeth_whiten: number;
  under_eye_soften: number;
}

export interface PhotoStudioRetouchState {
  preset: 'natural' | 'clean' | 'studio' | 'custom';
  selected_face_indices: number[];
  blemish: number;
  tone_evenness: number;
  shine_reduction: number;
  portrait_light: number;
  shadow_fill: number;
}

export type AutoEnhanceSourceQuality = 'auto' | 'clean' | 'low_light' | 'very_noisy';

export interface PhotoStudioAutoEnhanceState {
  enable_denoise: boolean;
  source_quality: AutoEnhanceSourceQuality;
  enable_face_restore: boolean;
  enable_upscale: boolean;
  enable_tone: boolean;
  enable_sharpen: boolean;
  upscale_scale: 2 | 4;
  restore_method: 'codeformer' | 'gfpgan_v1_4';
  fidelity: number;
}

export type DslrPreset = 'natural' | 'portrait' | 'landscape';
export type DslrGradePreset = 'natural' | 'warm' | 'cool' | 'studio';
export type DslrBackgroundMode = 'sharp' | 'portrait_blur' | 'off';
export type DslrDetailPreset = 'natural' | 'natural_plus' | 'crisp';
export type SkyReplacePreset = 'clear_blue' | 'sunset' | 'dramatic_clouds' | 'custom';

export interface PhotoStudioSkyReplaceState {
  sky_preset: SkyReplacePreset;
  sky_image_b64: string | null;
  blend_strength: number;
  confirmed: boolean;
}

export interface PhotoStudioDslrLookState {
  preset: DslrPreset;
  strength: number;
  enable_wb_exposure: boolean;
  wb_strength: number;
  exposure_strength: number;
  enable_local_tone: boolean;
  local_tone_strength: number;
  background_mode: DslrBackgroundMode;
  bokeh_radius: number;
  bokeh_feather: number;
  focus_x: number;
  focus_y: number;
  enable_clarity: boolean;
  clarity_strength: number;
  enable_denoise: boolean;
  denoise_strength: number;
  enable_sharpen: boolean;
  sharpen_strength: number;
  enable_upscale: boolean;
  grain_match: number;
  enable_grade_vignette: boolean;
  grade_preset: DslrGradePreset;
  grade_opacity: number;
  vignette_strength: number;
  detail_enhance_enabled: boolean;
  detail_preset: DslrDetailPreset;
  detail_strength: number;
  show_texture_heatmap: boolean;
  enable_dehaze: boolean;
  dehaze_strength: number;
  nature_vivid_enabled: boolean;
  nature_vivid_strength: number;
  protect_skin_tones: boolean;
}

export interface PhotoStudioPassportState {
  preset: 'india_passport_35x45' | 'india_visa_2x2' | 'us_2x2' | 'schengen_35x45' | 'aadhaar_pan' | 'exam_form' | 'custom_mm' | 'custom_px';
  width_mm: number | null;
  height_mm: number | null;
  width_px: number | null;
  height_px: number | null;
  dpi: number;
  bg_choice: 'white' | 'light_blue' | 'keep';
  target_kb: number | null;
}

export interface PhotoStudioPrivacyState {
  action: 'faces' | 'region_plates' | 'combined';
  selected_face_indices: number[];
  effect: 'blur' | 'pixelate' | 'sticker';
  strength: number;
  sticker_style: 'circle' | 'smile' | 'bar';
  detect_plates: boolean;
  mask_data_url: string | null;
}

export interface PhotoStudioRestoreState {
  auto_scratches: boolean;
  mask_data_url: string | null;
  defade: number;
  scan_deskew: boolean;
  scan_crop_borders: boolean;
  colorize_strength: number;
  face_restore: boolean;
  codeformer_fidelity: number;
}

export interface PhotoStudioCreativeState {
  filter_preset: 'none' | 'natural' | 'warm' | 'cool' | 'bw' | 'film' | 'vivid';
  artistic: 'none' | 'sketch' | 'pencil' | 'cartoon' | 'oil_paint';
  vignette: number;
  grain: number;
  split_tone_strength: number;
  split_shadow_hex: string;
  split_highlight_hex: string;
  lut_text: string | null;
  border_px: number;
  border_color: string;
  watermark_text: string;
  watermark_opacity: number;
}

export interface PhotoExifSummary {
  has_exif: boolean;
  has_gps: boolean;
  gps_tags: Record<string, string>;
  device_tags: Record<string, string>;
  time_tags: Record<string, string>;
  other_tags: Record<string, string>;
  total_tags: number;
}

export interface PhotoBatchStepConfig {
  id: string;
  kind: 'auto_enhance' | 'enhance' | 'background' | 'retouch' | 'creative' | 'privacy' | 'restore' | 'resize' | 'compress';
  params: Record<string, unknown>;
}

export interface PhotoBatchItemStatus {
  image_id: string;
  display_name: string;
  status: 'pending' | 'ok' | 'error' | 'skipped';
  output_image_id?: string | null;
  output_filename?: string | null;
  size_bytes?: number | null;
  error?: string | null;
}

export interface PhotoBatchJobStatus {
  batch_id: string;
  status: 'queued' | 'running' | 'done' | 'cancelled' | 'error';
  total: number;
  completed: number;
  succeeded: number;
  failed: number;
  progress: number;
  current_step: string;
  has_zip: boolean;
  items: PhotoBatchItemStatus[];
}

export interface PhotoBatchChainPreset {
  id: string;
  name: string;
  steps: PhotoBatchStepConfig[];
  naming_prefix: string;
  output_format: 'keep' | 'jpg' | 'png' | 'webp';
  target_kb: number | null;
  resize_max_side: number | null;
}

export interface PdfPiiItem {
  id: string;
  page: number;
  category: 'aadhaar' | 'pan' | 'email' | 'phone' | 'card' | string;
  value: string;
  masked_value: string;
  bbox: NormalizedRect;
}




