import type {
  AiStatusResponse,
  AnnotationItem,
  ChatToolProposal,
  CompareResult,
  EmbeddedFileItem,
  FileVersion,
  FontsCatalogResponse,
  FormFieldItem,
  ImageCanvasLayer,
  ImageOcrBox,
  ImageToolsItem,
  ImageToolsPreviewResult,
  ImageToolsProcessResult,
  ImageTranslatePreviewItem,
  ImageVersion,
  OcgLayerItem,
  OcrJobStatus,
  PageLabelItem,
  PdfImageItem,
  PdfLinkItem,
  PdfMetadataResponse,
  PdfTableItem,
  PhotoBatchJobStatus,
  PhotoDistractionSuggestion,
  PhotoExifSummary,
  PhotoFaceDetection,
  PhotoStudioInfoResponse,
  PhotoStudioJobStatus,
  PhotoStudioResultItem,
  TextBlockItem,
  TextExtractFormat,
  TocEntryItem,
  TranslateJobStatus,
  TranslatePreviewItem,
} from '../types';

const rawApiBase =
  (import.meta.env.VITE_API_URL as string | undefined) ||
  (import.meta.env.VITE_API_BASE_URL as string | undefined) ||
  '';
const API_ORIGIN = rawApiBase.replace(/\/+$/, '').replace(/\/api$/, '');
const API_BASE = `${API_ORIGIN}/api`;

let cachedCsrfToken = '';

function readCsrfCookie(): string {
  if (typeof document === 'undefined') return '';
  const match = document.cookie.match(/(?:^|;\s*)pdf_studio_csrf=([^;]+)/);
  return match ? decodeURIComponent(match[1]) : '';
}

export async function ensureSessionCsrf(forceRefresh = false): Promise<string> {
  if (!forceRefresh) {
    const fromCookie = readCsrfCookie() || cachedCsrfToken;
    if (fromCookie) {
      cachedCsrfToken = fromCookie;
      return fromCookie;
    }
  }
  try {
    const res = await fetch(`${API_BASE}/session`, {
      credentials: 'include',
      cache: 'no-store',
    });
    const hdr = res.headers.get('x-csrf-token');
    if (hdr) cachedCsrfToken = hdr;
    if (res.ok) {
      const body = (await res.json()) as { csrf_token?: string };
      if (body.csrf_token) cachedCsrfToken = body.csrf_token;
    }
  } catch {
    // Ignore transient bootstrap error
  }
  return readCsrfCookie() || cachedCsrfToken;
}

async function apiFetch(url: string, init: RequestInit = {}, retried = false): Promise<Response> {
  const method = (init.method || 'GET').toUpperCase();
  const headers = new Headers(init.headers);

  if (method !== 'GET' && method !== 'HEAD' && method !== 'OPTIONS') {
    const csrf = retried
      ? readCsrfCookie() || cachedCsrfToken || (await ensureSessionCsrf(true))
      : readCsrfCookie() || (await ensureSessionCsrf());
    if (csrf && !headers.has('X-CSRF-Token')) {
      headers.set('X-CSRF-Token', csrf);
    }
  }

  const response = await fetch(url, {
    ...init,
    headers,
    credentials: 'include',
  });
  const nextCsrf = response.headers.get('x-csrf-token');
  if (nextCsrf) cachedCsrfToken = nextCsrf;

  if (response.status === 403 && !retried && method !== 'GET' && method !== 'HEAD') {
    try {
      const text = await response.clone().text();
      const parsed = JSON.parse(text) as { error?: { code?: string } };
      const code = parsed?.error?.code;
      if (code === 'CSRF_ERROR' || code === 'INVALID_SESSION') {
        await ensureSessionCsrf(true);
        const retryHeaders = new Headers(init.headers);
        retryHeaders.delete('X-CSRF-Token');
        return apiFetch(url, { ...init, headers: retryHeaders }, true);
      }
    } catch {
      // Fall through to caller error handling
    }
  }
  return response;
}

export class ApiError extends Error {
  code: string;
  status: number;
  details?: Record<string, unknown>;

  constructor(message: string, code = 'API_ERROR', status = 400, details?: Record<string, unknown>) {
    super(message);
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

function parseJsonError(rawText: string, status: number): ApiError {
  try {
    const parsed = JSON.parse(rawText) as {
      error?: { code?: string; message?: string; details?: Record<string, unknown> };
    };
    if (parsed?.error?.code === 'FILE_NOT_FOUND') {
      return new ApiError('Session expired, please upload again.', 'FILE_NOT_FOUND', status, parsed.error.details);
    }
    if (parsed?.error?.message) {
      return new ApiError(
        parsed.error.message,
        parsed.error.code || 'API_ERROR',
        status,
        parsed.error.details,
      );
    }
  } catch {
    // Fallback below
  }
  return new ApiError(`Request failed (${status})`, 'HTTP_ERROR', status);
}

export async function uploadFile(
  file: File,
  onProgress?: (percent: number) => void,
  retried = false,
): Promise<FileVersion> {
  const csrf = retried
    ? await ensureSessionCsrf(true)
    : readCsrfCookie() || (await ensureSessionCsrf());
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${API_BASE}/upload`);
    xhr.withCredentials = true;
    if (csrf) {
      xhr.setRequestHeader('X-CSRF-Token', csrf);
    }

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) {
        onProgress(Math.round((event.loaded / event.total) * 100));
      }
    };

    xhr.onload = () => {
      const hdr = xhr.getResponseHeader('x-csrf-token');
      if (hdr) cachedCsrfToken = hdr;
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText) as FileVersion);
        } catch {
          reject(new ApiError('Invalid server response.', 'INVALID_RESPONSE', xhr.status));
        }
      } else if (xhr.status === 403 && !retried) {
        try {
          const parsed = JSON.parse(xhr.responseText) as { error?: { code?: string } };
          if (parsed?.error?.code === 'CSRF_ERROR' || parsed?.error?.code === 'INVALID_SESSION') {
            uploadFile(file, onProgress, true).then(resolve, reject);
            return;
          }
        } catch {
          // ignore
        }
        reject(parseJsonError(xhr.responseText, xhr.status));
      } else {
        if (xhr.status >= 500 && file.size > 15 * 1024 * 1024) {
          reject(
            new ApiError('File exceeds maximum allowed size of 15 MB.', 'FILE_TOO_LARGE', 413),
          );
          return;
        }
        reject(parseJsonError(xhr.responseText, xhr.status));
      }
    };

    xhr.onerror = () => {
      if (file.size > 15 * 1024 * 1024) {
        reject(
          new ApiError('File exceeds maximum allowed size of 15 MB.', 'FILE_TOO_LARGE', 413),
        );
        return;
      }
      reject(new ApiError('Network error while uploading file.', 'NETWORK_ERROR', 0));
    };

    const formData = new FormData();
    formData.append('file', file);
    xhr.send(formData);
  });
}

export async function deleteAllSessionFiles(): Promise<{ deleted_count: number }> {
  const response = await apiFetch(`${API_BASE}/files/delete_all`, { method: 'POST' });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as { deleted_count: number };
}

export async function editPdf(
  op: string,
  payload: Record<string, unknown>,
): Promise<FileVersion> {
  const response = await apiFetch(`${API_BASE}/edit/${encodeURIComponent(op)}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    throw parseJsonError(await response.text(), response.status);
  }
  return (await response.json()) as FileVersion;
}

export function getDownloadUrl(fileId: string, inline = false): string {
  const suffix = inline ? '?inline=true' : '';
  return `${API_BASE}/download/${encodeURIComponent(fileId)}${suffix}`;
}

export async function fetchSignedDownloadUrl(fileId: string, inline = false): Promise<string> {
  const qs = inline ? '?inline=true' : '';
  const response = await apiFetch(
    `${API_BASE}/files/${encodeURIComponent(fileId)}/download_url${qs}`,
  );
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  const body = (await response.json()) as { url: string };
  if (body.url.startsWith('http')) return body.url;
  return body.url.startsWith('/api') ? `${API_ORIGIN}${body.url}` : `${API_BASE}${body.url}`;
}

export async function fetchPdfBytes(fileId: string): Promise<Uint8Array> {
  const response = await apiFetch(getDownloadUrl(fileId, true));
  if (!response.ok) {
    throw parseJsonError(await response.text(), response.status);
  }
  const buf = await response.arrayBuffer();
  return new Uint8Array(buf);
}

export async function uploadAsset(
  file: File,
): Promise<{ asset_id: string; ext: string; size_bytes: number }> {
  const formData = new FormData();
  formData.append('file', file);
  const response = await apiFetch(`${API_BASE}/upload_asset`, {
    method: 'POST',
    body: formData,
  });
  if (!response.ok) {
    throw parseJsonError(await response.text(), response.status);
  }
  return (await response.json()) as { asset_id: string; ext: string; size_bytes: number };
}

export async function fetchTextBlocks(
  fileId: string,
  page?: number,
): Promise<TextBlockItem[]> {
  const qs = page ? `?page=${page}` : '';
  const response = await apiFetch(`${API_BASE}/files/${encodeURIComponent(fileId)}/text_blocks${qs}`);
  if (!response.ok) {
    throw parseJsonError(await response.text(), response.status);
  }
  const body = (await response.json()) as { blocks: TextBlockItem[] };
  return body.blocks;
}

export async function detectPdfPii(
  fileId: string,
  page?: number,
): Promise<import('../types').PdfPiiItem[]> {
  const qs = page ? `?page=${page}` : '';
  const response = await apiFetch(`${API_BASE}/files/${encodeURIComponent(fileId)}/detect_pii${qs}`);
  if (!response.ok) {
    throw parseJsonError(await response.text(), response.status);
  }
  const body = (await response.json()) as { items: import('../types').PdfPiiItem[] };
  return body.items;
}

export async function extractText(
  fileId: string,
  format: TextExtractFormat,
  page?: number,
): Promise<unknown> {
  const params = new URLSearchParams({ format });
  if (page) params.set('page', String(page));
  const response = await apiFetch(
    `${API_BASE}/files/${encodeURIComponent(fileId)}/extract_text?${params.toString()}`,
  );
  if (!response.ok) {
    throw parseJsonError(await response.text(), response.status);
  }
  const body = (await response.json()) as { format: string; data: unknown };
  return body.data;
}

export async function fetchTables(fileId: string, page?: number): Promise<PdfTableItem[]> {
  const qs = page ? `?page=${page}` : '';
  const response = await apiFetch(`${API_BASE}/files/${encodeURIComponent(fileId)}/tables${qs}`);
  if (!response.ok) {
    throw parseJsonError(await response.text(), response.status);
  }
  const body = (await response.json()) as { tables: PdfTableItem[] };
  return body.tables;
}

export function getTablesExportUrl(
  fileId: string,
  format: 'csv' | 'xlsx',
  page?: number,
): string {
  const params = new URLSearchParams({ format });
  if (page) params.set('page', String(page));
  return `${API_BASE}/files/${encodeURIComponent(fileId)}/tables/export?${params.toString()}`;
}

export async function fetchImages(fileId: string, page?: number): Promise<PdfImageItem[]> {
  const qs = page ? `?page=${page}` : '';
  const response = await apiFetch(`${API_BASE}/files/${encodeURIComponent(fileId)}/images${qs}`);
  if (!response.ok) {
    throw parseJsonError(await response.text(), response.status);
  }
  const body = (await response.json()) as { images: PdfImageItem[] };
  return body.images;
}

export function getImagePreviewUrl(fileId: string, xref: number): string {
  return `${API_BASE}/files/${encodeURIComponent(fileId)}/images/${xref}/preview`;
}

export function getExtractAllImagesUrl(fileId: string): string {
  return `${API_BASE}/files/${encodeURIComponent(fileId)}/images/extract`;
}

export function getExportPagesImagesUrl(
  fileId: string,
  opts: { format: 'png' | 'jpg'; dpi: number; grayscale: boolean; pages?: string },
): string {
  const params = new URLSearchParams({
    format: opts.format,
    dpi: String(opts.dpi),
    grayscale: String(opts.grayscale),
  });
  if (opts.pages && opts.pages.trim()) {
    params.set('pages', opts.pages.trim());
  }
  return `${API_BASE}/files/${encodeURIComponent(fileId)}/export_images?${params.toString()}`;
}

export async function uploadRawAsset(
  file: File,
): Promise<{ asset_id: string; ext: string; size_bytes: number; original_name: string }> {
  const formData = new FormData();
  formData.append('file', file);
  const response = await apiFetch(`${API_BASE}/upload_raw_asset`, {
    method: 'POST',
    body: formData,
  });
  if (!response.ok) {
    throw parseJsonError(await response.text(), response.status);
  }
  return (await response.json()) as {
    asset_id: string;
    ext: string;
    size_bytes: number;
    original_name: string;
  };
}

export async function fetchAnnotations(
  fileId: string,
  page?: number,
): Promise<AnnotationItem[]> {
  const qs = page ? `?page=${page}` : '';
  const response = await apiFetch(`${API_BASE}/files/${encodeURIComponent(fileId)}/annotations${qs}`);
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return ((await response.json()) as { annotations: AnnotationItem[] }).annotations;
}

export async function fetchPageLabels(fileId: string): Promise<PageLabelItem[]> {
  const response = await apiFetch(`${API_BASE}/files/${encodeURIComponent(fileId)}/page_labels`);
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return ((await response.json()) as { labels: PageLabelItem[] }).labels;
}

export async function fetchFormFields(fileId: string): Promise<FormFieldItem[]> {
  const response = await apiFetch(`${API_BASE}/files/${encodeURIComponent(fileId)}/forms`);
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return ((await response.json()) as { fields: FormFieldItem[] }).fields;
}

export async function fetchLinks(fileId: string, page?: number): Promise<PdfLinkItem[]> {
  const qs = page ? `?page=${page}` : '';
  const response = await apiFetch(`${API_BASE}/files/${encodeURIComponent(fileId)}/links${qs}`);
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return ((await response.json()) as { links: PdfLinkItem[] }).links;
}

export async function fetchToc(fileId: string): Promise<TocEntryItem[]> {
  const response = await apiFetch(`${API_BASE}/files/${encodeURIComponent(fileId)}/toc`);
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return ((await response.json()) as { entries: TocEntryItem[] }).entries;
}

export async function fetchPdfMetadata(fileId: string): Promise<PdfMetadataResponse> {
  const response = await apiFetch(`${API_BASE}/files/${encodeURIComponent(fileId)}/metadata`);
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as PdfMetadataResponse;
}

export async function fetchEmbeddedFiles(fileId: string): Promise<EmbeddedFileItem[]> {
  const response = await apiFetch(`${API_BASE}/files/${encodeURIComponent(fileId)}/embedded`);
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return ((await response.json()) as { files: EmbeddedFileItem[] }).files;
}

export function getEmbeddedFileDownloadUrl(fileId: string, name: string): string {
  return `${API_BASE}/files/${encodeURIComponent(fileId)}/embedded/${encodeURIComponent(name)}`;
}

export async function fetchOcgLayers(fileId: string): Promise<OcgLayerItem[]> {
  const response = await apiFetch(`${API_BASE}/files/${encodeURIComponent(fileId)}/layers`);
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return ((await response.json()) as { layers: OcgLayerItem[] }).layers;
}

export async function convertMarkupToPdf(
  content: string,
  mode: 'markdown' | 'html',
): Promise<FileVersion> {
  const response = await apiFetch(`${API_BASE}/convert/markup`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ content, mode }),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as FileVersion;
}

export async function compareTwoPdfs(
  fileIdA: string,
  fileIdB: string,
): Promise<CompareResult> {
  const response = await apiFetch(`${API_BASE}/compare`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ file_id_a: fileIdA, file_id_b: fileIdB }),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as CompareResult;
}

export async function startOcrJob(payload: {
  file_id: string;
  language: string;
  output_mode: string;
  dpi: number;
  page_range?: string;
}): Promise<OcrJobStatus> {
  const response = await apiFetch(`${API_BASE}/ocr/start`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as OcrJobStatus;
}

export async function fetchOcrJob(jobId: string): Promise<OcrJobStatus> {
  const response = await apiFetch(`${API_BASE}/ocr/jobs/${encodeURIComponent(jobId)}`);
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as OcrJobStatus;
}

export function getFontFileUrl(fontId: string): string {
  return `${API_BASE}/fonts/${encodeURIComponent(fontId)}/file`;
}

export async function fetchAvailableFonts(): Promise<FontsCatalogResponse> {
  const response = await apiFetch(`${API_BASE}/fonts`);
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as FontsCatalogResponse;
}

export async function fetchAiStatus(): Promise<AiStatusResponse> {
  const response = await apiFetch(`${API_BASE}/ai/status`);
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as AiStatusResponse;
}

export async function previewTranslation(payload: {
  file_id: string;
  target_language: string;
  scope: 'whole' | 'range' | 'block';
  page_range?: string;
  block_id?: string;
  preserve_entities?: boolean;
}): Promise<{ consent_notice: string; target_language: string; samples: TranslatePreviewItem[] }> {
  const response = await apiFetch(`${API_BASE}/ai/translate/preview`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as {
    consent_notice: string;
    target_language: string;
    samples: TranslatePreviewItem[];
  };
}

export async function startTranslationJob(payload: {
  file_id: string;
  target_language: string;
  scope: 'whole' | 'range' | 'block';
  page_range?: string;
  block_id?: string;
  mode: 'replace' | 'copy' | 'bilingual';
  preserve_entities?: boolean;
}): Promise<TranslateJobStatus> {
  const response = await apiFetch(`${API_BASE}/ai/translate/start`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as TranslateJobStatus;
}

export async function fetchTranslationJob(jobId: string): Promise<TranslateJobStatus> {
  const response = await apiFetch(`${API_BASE}/ai/translate/jobs/${encodeURIComponent(jobId)}`);
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as TranslateJobStatus;
}

export async function cancelTranslationJob(jobId: string): Promise<TranslateJobStatus> {
  const response = await apiFetch(`${API_BASE}/ai/translate/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: 'POST',
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as TranslateJobStatus;
}

export async function streamChatMessage(
  payload: {
    file_id: string;
    message: string;
    current_page: number;
    history: Array<{ role: string; content: string }>;
  },
  callbacks: {
    signal?: AbortSignal;
    onToken: (delta: string) => void;
    onToolProposal: (proposal: ChatToolProposal) => void;
    onDone: (data: {
      reply: string;
      references: number[];
      tool_proposal?: ChatToolProposal | null;
    }) => void;
    onError: (code: string, message: string) => void;
  },
): Promise<void> {
  const response = await apiFetch(`${API_BASE}/ai/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal: callbacks.signal,
  });
  if (!response.ok) {
    throw parseJsonError(await response.text(), response.status);
  }
  const reader = response.body?.getReader();
  if (!reader) {
    throw new ApiError('Streaming response unavailable.', 'STREAM_UNAVAILABLE', 500);
  }

  const decoder = new TextDecoder();
  let buffer = '';

  const dispatchFrame = (rawFrame: string) => {
    let eventName = 'message';
    const dataLines: string[] = [];
    for (const line of rawFrame.split(/\r?\n/)) {
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (dataLines.length === 0) return;
    const dataStr = dataLines.join('\n');
    try {
      const parsed = JSON.parse(dataStr) as Record<string, unknown>;
      if (eventName === 'token' && typeof parsed.delta === 'string') {
        callbacks.onToken(parsed.delta);
      } else if (eventName === 'tool_proposal') {
        callbacks.onToolProposal({
          ...(parsed as unknown as ChatToolProposal),
          status: 'pending',
        });
      } else if (eventName === 'done') {
        callbacks.onDone({
          reply: String(parsed.reply || ''),
          references: Array.isArray(parsed.references) ? (parsed.references as number[]) : [],
          tool_proposal: parsed.tool_proposal
            ? { ...(parsed.tool_proposal as ChatToolProposal), status: 'pending' }
            : null,
        });
      } else if (eventName === 'error') {
        callbacks.onError(
          String(parsed.code || 'AI_ERROR'),
          String(parsed.message || 'Chat failed.'),
        );
      }
    } catch {
      // Ignore partial frames
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() ?? '';
    for (const frame of parts) {
      if (frame.trim()) dispatchFrame(frame);
    }
  }
  if (buffer.trim()) {
    dispatchFrame(buffer);
  }
}

export async function uploadImageFile(file: File): Promise<ImageVersion> {
  await ensureSessionCsrf();
  const formData = new FormData();
  formData.append('file', file);
  let response: Response;
  try {
    response = await apiFetch(`${API_BASE}/image/upload`, {
      method: 'POST',
      body: formData,
    });
  } catch {
    if (file.size > 5 * 1024 * 1024) {
      throw new ApiError('Image exceeds maximum allowed size of 5 MB.', 'FILE_TOO_LARGE', 413);
    }
    throw new ApiError('Network error while uploading image.', 'NETWORK_ERROR', 0);
  }
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as ImageVersion;
}

export async function fetchImageBlobUrl(imageId: string): Promise<string> {
  const response = await apiFetch(`${API_BASE}/image/${encodeURIComponent(imageId)}/view`);
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  const blob = await response.blob();
  return URL.createObjectURL(blob);
}

export async function fetchSignedImageDownloadUrl(
  imageId: string,
  format: 'png' | 'jpg' | 'webp' = 'png',
  quality = 92,
): Promise<string> {
  const response = await apiFetch(
    `${API_BASE}/image/${encodeURIComponent(imageId)}/download_url?format=${format}&quality=${quality}`,
  );
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  const data = (await response.json()) as { url: string };
  if (data.url.startsWith('http')) return data.url;
  return data.url.startsWith('/api') ? `${API_ORIGIN}${data.url}` : `${API_BASE}${data.url}`;
}

export async function detectImageOcrBoxes(
  imageId: string,
  language: 'eng' | 'hin' | 'eng+hin' = 'eng+hin',
): Promise<{
  image_id: string;
  language: string;
  boxes: ImageOcrBox[];
  full_text: string;
}> {
  const response = await apiFetch(`${API_BASE}/image/${encodeURIComponent(imageId)}/ocr`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ language }),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as {
    image_id: string;
    language: string;
    boxes: ImageOcrBox[];
    full_text: string;
  };
}

export async function extractImageOcrText(
  imageId: string,
  language: 'eng' | 'hin' | 'eng+hin' = 'eng+hin',
): Promise<string> {
  const response = await apiFetch(
    `${API_BASE}/image/${encodeURIComponent(imageId)}/extract_text?language=${language}`,
  );
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return ((await response.json()) as { text: string }).text;
}

export async function editImageOp(
  op:
    | 'replace_text'
    | 'layers'
    | 'crop'
    | 'rotate'
    | 'flip'
    | 'resize'
    | 'adjust'
    | 'filter'
    | 'region_effect'
    | 'remove_bg',
  payload: Record<string, unknown>,
): Promise<ImageVersion> {
  const response = await apiFetch(`${API_BASE}/image/edit/${op}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as ImageVersion;
}

export async function commitImageLayers(
  imageId: string,
  layers: ImageCanvasLayer[],
): Promise<ImageVersion> {
  const serialized = layers.map(({ id: _id, ...rest }) => rest);
  return editImageOp('layers', { image_id: imageId, layers: serialized });
}

export async function previewImageTranslation(
  imageId: string,
  payload: {
    target_language: string;
    ocr_language?: 'eng' | 'hin' | 'eng+hin';
    preserve_entities?: boolean;
  },
): Promise<{
  image_id: string;
  target_language: string;
  font_id: string;
  rtl: boolean;
  consent_notice: string;
  preview: ImageTranslatePreviewItem[];
}> {
  const response = await apiFetch(
    `${API_BASE}/image/${encodeURIComponent(imageId)}/translate/preview`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    },
  );
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as {
    image_id: string;
    target_language: string;
    font_id: string;
    rtl: boolean;
    consent_notice: string;
    preview: ImageTranslatePreviewItem[];
  };
}

export async function applyImageTranslation(
  imageId: string,
  payload: {
    target_language: string;
    items: Array<{
      bbox: { x: number; y: number; width: number; height: number };
      translated_text: string;
      color?: string;
    }>;
  },
): Promise<ImageVersion> {
  const response = await apiFetch(
    `${API_BASE}/image/${encodeURIComponent(imageId)}/translate/apply`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    },
  );
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as ImageVersion;
}

export async function convertImageToPdf(imageId: string): Promise<FileVersion> {
  const response = await apiFetch(`${API_BASE}/image/${encodeURIComponent(imageId)}/to_pdf`, {
    method: 'POST',
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as FileVersion;
}

// ---------- Image Tools APIs ----------

export async function uploadImageToolsFiles(
  files: File[],
  options: { keepExif?: boolean; keepAnimation?: boolean; keepUntilDeleted?: boolean } = {},
): Promise<{ items: ImageToolsItem[]; disclaimer: string }> {
  const form = new FormData();
  for (const f of files) {
    form.append('files', f);
  }
  const qs = new URLSearchParams();
  if (options.keepExif) qs.set('keep_exif', 'true');
  if (options.keepAnimation) qs.set('keep_animation', 'true');
  if (options.keepUntilDeleted) qs.set('keep_until_deleted', 'true');
  const query = qs.toString() ? `?${qs.toString()}` : '';
  const response = await apiFetch(`${API_BASE}/image-tools/upload${query}`, {
    method: 'POST',
    body: form,
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as { items: ImageToolsItem[]; disclaimer: string };
}

export async function previewImageTools(
  payload: Record<string, unknown>,
  signal?: AbortSignal,
): Promise<ImageToolsPreviewResult> {
  const response = await apiFetch(`${API_BASE}/image-tools/preview`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as ImageToolsPreviewResult;
}

export async function processImageTools(
  payload: Record<string, unknown>,
): Promise<ImageToolsProcessResult> {
  const response = await apiFetch(`${API_BASE}/image-tools/process`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as ImageToolsProcessResult;
}

export async function deleteImageToolsFile(imageId: string): Promise<{ deleted: boolean }> {
  const response = await apiFetch(`${API_BASE}/image-tools/file/${encodeURIComponent(imageId)}`, {
    method: 'DELETE',
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as { deleted: boolean };
}

export function getImageToolsDownloadUrl(imageId: string, inline = false, name?: string): string {
  const qs = new URLSearchParams();
  if (inline) qs.set('inline', 'true');
  if (name) qs.set('name', name);
  const s = qs.toString();
  return `${API_BASE}/image-tools/download/${encodeURIComponent(imageId)}${s ? `?${s}` : ''}`;
}

export async function sendImageToolsToPdf(imageId: string): Promise<FileVersion> {
  const response = await apiFetch(`${API_BASE}/image-tools/to_pdf`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_id: imageId }),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as FileVersion;
}

export async function sendImageToolsToImageStudio(imageId: string): Promise<ImageVersion> {
  const response = await apiFetch(`${API_BASE}/image-tools/to_image_studio`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_id: imageId }),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as ImageVersion;
}

// ---------- Photo Studio APIs ----------

export async function getPhotoStudioInfo(): Promise<PhotoStudioInfoResponse> {
  const response = await apiFetch(`${API_BASE}/photo-studio/info`);
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as PhotoStudioInfoResponse;
}

export async function freePhotoStudioMemory(): Promise<{ unloaded_sessions: number }> {
  const response = await apiFetch(`${API_BASE}/photo-studio/hardware/free-memory`, {
    method: 'POST',
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as { unloaded_sessions: number };
}

export async function downloadPhotoStudioModel(
  modelId: string,
  sync = false,
): Promise<{ status: string; percent: number; downloaded_bytes?: number; error?: string | null }> {
  const response = await apiFetch(
    `${API_BASE}/photo-studio/models/${encodeURIComponent(modelId)}/download${sync ? '?sync=true' : ''}`,
    { method: 'POST' },
  );
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as { status: string; percent: number; downloaded_bytes?: number; error?: string | null };
}

export async function getPhotoStudioModelDownloadStatus(
  modelId: string,
): Promise<{ model_id: string; status: string; percent: number; downloaded_bytes?: number; total_bytes?: number; error?: string | null }> {
  const response = await apiFetch(`${API_BASE}/photo-studio/models/${encodeURIComponent(modelId)}/download-status`);
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as {
    model_id: string;
    status: string;
    percent: number;
    downloaded_bytes?: number;
    total_bytes?: number;
    error?: string | null;
  };
}

export async function uploadPhotoStudioFiles(
  files: File[],
  options: { keepExif?: boolean; keepUntilDeleted?: boolean } = {},
): Promise<{ items: ImageToolsItem[]; disclaimer: string }> {
  const form = new FormData();
  for (const f of files) form.append('files', f);
  const qs = new URLSearchParams();
  if (options.keepExif) qs.set('keep_exif', 'true');
  if (options.keepUntilDeleted) qs.set('keep_until_deleted', 'true');
  const query = qs.toString() ? `?${qs.toString()}` : '';
  const response = await apiFetch(`${API_BASE}/photo-studio/upload${query}`, {
    method: 'POST',
    body: form,
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as { items: ImageToolsItem[]; disclaimer: string };
}

export async function estimatePhotoStudioOp(
  payload: Record<string, unknown>,
  signal?: AbortSignal,
): Promise<{ estimated_seconds: number; device: string; device_label: string }> {
  const response = await apiFetch(`${API_BASE}/photo-studio/estimate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as { estimated_seconds: number; device: string; device_label: string };
}

export async function previewPhotoStudioOp(
  payload: Record<string, unknown>,
  signal?: AbortSignal,
): Promise<{
  preview_data_url: string;
  width: number;
  height: number;
  ext: string;
  ai_enhanced: boolean;
  ai_note?: string | null;
  meta: Record<string, unknown>;
}> {
  const response = await apiFetch(`${API_BASE}/photo-studio/preview`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as {
    preview_data_url: string;
    width: number;
    height: number;
    ext: string;
    ai_enhanced: boolean;
    ai_note?: string | null;
    meta: Record<string, unknown>;
  };
}

export async function applyPhotoStudioOp(
  payload: Record<string, unknown>,
): Promise<PhotoStudioResultItem> {
  const response = await apiFetch(`${API_BASE}/photo-studio/apply`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as PhotoStudioResultItem;
}

export async function enqueuePhotoStudioJob(
  payload: Record<string, unknown>,
): Promise<PhotoStudioJobStatus> {
  const response = await apiFetch(`${API_BASE}/photo-studio/jobs/apply`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as PhotoStudioJobStatus;
}

export async function getPhotoStudioJobStatus(jobId: string): Promise<PhotoStudioJobStatus> {
  const response = await apiFetch(`${API_BASE}/photo-studio/job/${encodeURIComponent(jobId)}`);
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as PhotoStudioJobStatus;
}

export async function cancelPhotoStudioJob(jobId: string): Promise<PhotoStudioJobStatus> {
  const response = await apiFetch(`${API_BASE}/photo-studio/job/${encodeURIComponent(jobId)}/cancel`, {
    method: 'POST',
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as PhotoStudioJobStatus;
}

export async function detectPhotoDistractions(
  imageId: string,
): Promise<{ suggestions: PhotoDistractionSuggestion[] }> {
  const response = await apiFetch(`${API_BASE}/photo-studio/distractions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_id: imageId }),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as { suggestions: PhotoDistractionSuggestion[] };
}

export async function detectPhotoFaces(
  imageId: string,
): Promise<{ faces: PhotoFaceDetection[]; count: number }> {
  const response = await apiFetch(`${API_BASE}/photo-studio/face/detect`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_id: imageId }),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as { faces: PhotoFaceDetection[]; count: number };
}

export function getPhotoStudioDownloadUrl(
  imageId: string,
  options: { format?: 'auto' | 'png' | 'jpg' | 'webp'; quality?: number; inline?: boolean; name?: string } = {},
): string {
  const qs = new URLSearchParams();
  if (options.format && options.format !== 'auto') qs.set('format', options.format);
  if (options.quality) qs.set('quality', String(options.quality));
  if (options.inline) qs.set('inline', 'true');
  if (options.name) qs.set('name', options.name);
  const s = qs.toString();
  return `${API_BASE}/photo-studio/download/${encodeURIComponent(imageId)}${s ? `?${s}` : ''}`;
}

export async function deletePhotoStudioFile(imageId: string): Promise<{ deleted: boolean }> {
  const response = await apiFetch(`${API_BASE}/photo-studio/file/${encodeURIComponent(imageId)}`, {
    method: 'DELETE',
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as { deleted: boolean };
}

export async function sendPhotoStudioToPdf(imageId: string): Promise<FileVersion> {
  const response = await apiFetch(`${API_BASE}/photo-studio/to_pdf`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_id: imageId }),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as FileVersion;
}

export async function sendPhotoStudioToImageStudio(imageId: string): Promise<ImageVersion> {
  const response = await apiFetch(`${API_BASE}/photo-studio/to_image_studio`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_id: imageId }),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as ImageVersion;
}

export async function sendPhotoStudioToImageTools(imageId: string): Promise<ImageToolsItem> {
  const response = await apiFetch(`${API_BASE}/photo-studio/to_image_tools`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_id: imageId }),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as ImageToolsItem;
}

export async function generatePassportSheet(payload: {
  image_id: string;
  sheet_size: '4x6' | 'a4';
  copies: number;
  cut_lines: boolean;
  dpi: number;
  output_format: 'jpg' | 'png' | 'pdf';
}): Promise<{ blob: Blob; meta: Record<string, unknown> }> {
  const response = await apiFetch(`${API_BASE}/photo-studio/passport/sheet`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  const blob = await response.blob();
  let meta: Record<string, unknown> = {};
  const rawMeta = response.headers.get('X-Passport-Sheet-Meta');
  if (rawMeta) {
    try {
      meta = JSON.parse(rawMeta) as Record<string, unknown>;
    } catch {
      // ignore malformed meta header
    }
  }
  return { blob, meta };
}

export async function downloadPassportTargetKb(payload: Record<string, unknown>): Promise<{ blob: Blob; bytes: number }> {
  const response = await apiFetch(`${API_BASE}/photo-studio/passport/download-target`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  const blob = await response.blob();
  const bytesHdr = Number(response.headers.get('X-Output-Bytes') || blob.size);
  return { blob, bytes: bytesHdr };
}

export async function inspectPhotoExif(imageId: string): Promise<PhotoExifSummary> {
  const response = await apiFetch(`${API_BASE}/photo-studio/privacy/exif/inspect`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_id: imageId }),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as PhotoExifSummary;
}

export async function cleanPhotoExif(payload: {
  image_id: string;
  remove_all: boolean;
  strip_gps: boolean;
  strip_device: boolean;
  strip_time: boolean;
  strip_other: boolean;
}): Promise<PhotoStudioResultItem & { exif_clean?: Record<string, unknown> }> {
  const response = await apiFetch(`${API_BASE}/photo-studio/privacy/exif/clean`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as PhotoStudioResultItem & { exif_clean?: Record<string, unknown> };
}

export async function detectPhotoScratches(imageId: string): Promise<{
  image_id: string;
  scratch_pixels: number;
  mask_data_url: string;
  colorize_note: string;
}> {
  const response = await apiFetch(`${API_BASE}/photo-studio/restore/scratches/detect`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_id: imageId }),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as {
    image_id: string;
    scratch_pixels: number;
    mask_data_url: string;
    colorize_note: string;
  };
}

export async function createPhotoCollage(payload: {
  image_ids: string[];
  cols: number;
  tile_w: number;
  tile_h: number;
  gap_px: number;
  bg_color: string;
  as_pdf: boolean;
}): Promise<{ blob: Blob; meta: Record<string, unknown> }> {
  const response = await apiFetch(`${API_BASE}/photo-studio/creative/collage`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  const blob = await response.blob();
  let meta: Record<string, unknown> = {};
  const rawMeta = response.headers.get('X-Collage-Meta');
  if (rawMeta) {
    try {
      meta = JSON.parse(rawMeta) as Record<string, unknown>;
    } catch {
      // ignore malformed header
    }
  }
  return { blob, meta };
}

export async function startPhotoBatch(payload: {
  image_ids: string[];
  steps: { kind: string; params: Record<string, unknown> }[];
  naming_prefix: string;
  output_format: 'keep' | 'jpg' | 'png' | 'webp';
  target_kb?: number | null;
  resize_max_side?: number | null;
}): Promise<PhotoBatchJobStatus> {
  const response = await apiFetch(`${API_BASE}/photo-studio/batch`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as PhotoBatchJobStatus;
}

export async function getPhotoBatchStatus(batchId: string): Promise<PhotoBatchJobStatus> {
  const response = await apiFetch(`${API_BASE}/photo-studio/batch/${encodeURIComponent(batchId)}`);
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as PhotoBatchJobStatus;
}

export async function cancelPhotoBatch(batchId: string): Promise<PhotoBatchJobStatus> {
  const response = await apiFetch(`${API_BASE}/photo-studio/batch/${encodeURIComponent(batchId)}/cancel`, {
    method: 'POST',
  });
  if (!response.ok) throw parseJsonError(await response.text(), response.status);
  return (await response.json()) as PhotoBatchJobStatus;
}

export function getPhotoBatchZipUrl(batchId: string): string {
  return `${API_BASE}/photo-studio/batch/${encodeURIComponent(batchId)}/download-zip`;
}
