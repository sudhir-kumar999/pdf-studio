import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Alert,
  AppBar,
  Badge,
  BottomNavigation,
  BottomNavigationAction,
  Box,
  Button,
  Checkbox,
  Chip,
  Drawer,
  FormControl,
  FormControlLabel,
  IconButton,
  InputLabel,
  LinearProgress,
  List,
  ListItemButton,
  ListItemText,
  MenuItem,
  Paper,
  Popover,
  Select,
  Slider,
  Stack,
  Tab,
  Tabs,
  Toolbar,
  Tooltip,
  Typography,
  useMediaQuery,
  useTheme,
} from '@mui/material';
import AutoFixHighOutlinedIcon from '@mui/icons-material/AutoFixHighOutlined';
import CloudUploadOutlinedIcon from '@mui/icons-material/CloudUploadOutlined';
import MemoryIcon from '@mui/icons-material/Memory';
import DownloadOutlinedIcon from '@mui/icons-material/DownloadOutlined';
import DeleteForeverOutlinedIcon from '@mui/icons-material/DeleteForeverOutlined';
import UndoIcon from '@mui/icons-material/Undo';
import RedoIcon from '@mui/icons-material/Redo';
import HistoryIcon from '@mui/icons-material/History';
import TuneIcon from '@mui/icons-material/Tune';
import DarkModeOutlinedIcon from '@mui/icons-material/DarkModeOutlined';
import LightModeOutlinedIcon from '@mui/icons-material/LightModeOutlined';
import HelpOutlineOutlinedIcon from '@mui/icons-material/HelpOutlineOutlined';
import CheckIcon from '@mui/icons-material/Check';
import CloseIcon from '@mui/icons-material/Close';
import BrushOutlinedIcon from '@mui/icons-material/BrushOutlined';
import PhotoSizeSelectLargeOutlinedIcon from '@mui/icons-material/PhotoSizeSelectLargeOutlined';
import PictureAsPdfOutlinedIcon from '@mui/icons-material/PictureAsPdfOutlined';
import StopCircleOutlinedIcon from '@mui/icons-material/StopCircleOutlined';
import { useQueryClient } from '@tanstack/react-query';
import {
  ApiError,
  applyPhotoStudioOp,
  cancelPhotoBatch,
  cancelPhotoStudioJob,
  cleanPhotoExif,
  createPhotoCollage,
  deleteAllSessionFiles,
  detectPhotoDistractions,
  detectPhotoFaces,
  detectPhotoScratches,
  downloadPassportTargetKb,
  enqueuePhotoStudioJob,
  estimatePhotoStudioOp,
  generatePassportSheet,
  getPhotoBatchStatus,
  getPhotoBatchZipUrl,
  getPhotoStudioDownloadUrl,
  getPhotoStudioInfo,
  getPhotoStudioJobStatus,
  inspectPhotoExif,
  previewPhotoStudioOp,
  sendPhotoStudioToImageStudio,
  sendPhotoStudioToImageTools,
  sendPhotoStudioToPdf,
  startPhotoBatch,
  uploadPhotoStudioFiles,
} from '../../api/client';
import { useEditorStore } from '../../store/useEditorStore';
import type {
  DslrPreset,
  ImageToolsItem,
  PhotoBatchJobStatus,
  PhotoDistractionSuggestion,
  PhotoExifSummary,
  PhotoFaceDetection,
  PhotoStudioAutoEnhanceState,
  PhotoStudioBackgroundState,
  PhotoStudioCreativeState,
  PhotoStudioDslrLookState,
  PhotoStudioEnhanceState,
  PhotoStudioFaceState,
  PhotoStudioInfoResponse,
  PhotoStudioJobStatus,
  PhotoStudioPassportState,
  PhotoStudioPrivacyState,
  PhotoStudioRestoreState,
  PhotoStudioResultItem,
  PhotoStudioRetouchState,
  PhotoStudioSkyReplaceState,
  PhotoStudioTabId,
} from '../../types';
import { AppModeTabs } from '../AppModeTabs';
import { FooterNotice } from '../FooterNotice';
import { BeforeAfterSlider } from '../image-tools/BeforeAfterSlider';
import { BackgroundTabPanel, DEFAULT_BACKGROUND_STATE } from './BackgroundTabPanel';
import { BatchTabPanel } from './BatchTabPanel';
import { CreativeTabPanel } from './CreativeTabPanel';
import {
  DEFAULT_AUTO_ENHANCE_STATE,
  DEFAULT_DSLR_LOOK_STATE,
  DEFAULT_ENHANCE_STATE,
  DEFAULT_SKY_REPLACE_STATE,
  EnhanceTabPanel,
} from './EnhanceTabPanel';
import { DEFAULT_FACE_STATE, FaceTabPanel, type FaceCompareItem } from './FaceTabPanel';
import { HardwareModelsDialog } from './HardwareModelsDialog';
import { MaskBrushCanvas, type MaskBrushCanvasHandle } from './MaskBrushCanvas';
import { PassportTabPanel } from './PassportTabPanel';
import { PrivacyTabPanel } from './PrivacyTabPanel';
import { RestoreTabPanel } from './RestoreTabPanel';
import { DEFAULT_RETOUCH_STATE, RetouchTabPanel } from './RetouchTabPanel';

const ACCEPTED_PHOTO_TYPES =
  '.jpg,.jpeg,.png,.webp,.bmp,.tif,.tiff,.gif,.heic,.heif,.avif,.ico,image/*';

const PHOTO_TABS: Array<{ id: PhotoStudioTabId; label: string }> = [
  { id: 'enhance', label: 'Enhance' },
  { id: 'background', label: 'Background' },
  { id: 'face', label: 'Face' },
  { id: 'retouch', label: 'Retouch' },
  { id: 'passport', label: 'Passport & Print' },
  { id: 'privacy', label: 'Privacy' },
  { id: 'restore', label: 'Restore' },
  { id: 'creative', label: 'Creative' },
  { id: 'batch', label: 'Batch' },
];

const DEFAULT_PASSPORT_STATE: PhotoStudioPassportState = {
  preset: 'india_passport_35x45',
  width_mm: 35,
  height_mm: 45,
  width_px: 413,
  height_px: 531,
  dpi: 300,
  bg_choice: 'white',
  target_kb: null,
};

const DEFAULT_PRIVACY_STATE: PhotoStudioPrivacyState = {
  action: 'faces',
  selected_face_indices: [],
  effect: 'blur',
  strength: 24,
  sticker_style: 'circle',
  detect_plates: false,
  mask_data_url: null,
};

const DEFAULT_RESTORE_STATE: PhotoStudioRestoreState = {
  auto_scratches: true,
  mask_data_url: null,
  defade: 0.4,
  scan_deskew: false,
  scan_crop_borders: false,
  colorize_strength: 0,
  face_restore: false,
  codeformer_fidelity: 0.7,
};

const DEFAULT_CREATIVE_STATE: PhotoStudioCreativeState = {
  filter_preset: 'none',
  artistic: 'none',
  vignette: 0,
  grain: 0,
  split_tone_strength: 0,
  split_shadow_hex: '#1e3a8a',
  split_highlight_hex: '#fde68a',
  lut_text: null,
  border_px: 0,
  border_color: '#ffffff',
  watermark_text: '',
  watermark_opacity: 0.35,
};

export function PhotoStudioWorkspace() {
  const theme = useTheme();
  const isMobile = useMediaQuery(theme.breakpoints.down('md'));
  const queryClient = useQueryClient();

  const fileInputRef = useRef<HTMLInputElement>(null);
  const brushCanvasRef = useRef<MaskBrushCanvasHandle>(null);

  const activeTab = useEditorStore((s) => s.photoStudioTab);
  const setActiveTab = useEditorStore((s) => s.setPhotoStudioTab);
  const themeMode = useEditorStore((s) => s.themeMode);
  const toggleTheme = useEditorStore((s) => s.toggleTheme);
  const setHelpOpen = useEditorStore((s) => s.setHelpOpen);
  const showToast = useEditorStore((s) => s.showToast);
  const setWorkspaceMode = useEditorStore((s) => s.setWorkspaceMode);
  const setPendingStudioImage = useEditorStore((s) => s.setPendingStudioImage);
  const loadInitialVersion = useEditorStore((s) => s.loadInitialVersion);
  const resetDocument = useEditorStore((s) => s.resetDocument);

  // Version stack for the active photo (index 0 = uploaded original)
  const [versions, setVersions] = useState<PhotoStudioResultItem[]>([]);
  const [versionIndex, setVersionIndex] = useState<number>(-1);
  const currentVersion = versionIndex >= 0 && versionIndex < versions.length ? versions[versionIndex] : null;
  const originalVersion = versions.length > 0 ? versions[0] : null;

  const [dragging, setDragging] = useState(false);
  const [keepExif, setKeepExif] = useState(false);
  const [keepUntilDeleted, setKeepUntilDeleted] = useState(false);
  const [busyMessage, setBusyMessage] = useState<string | null>(null);
  const [deletingAll, setDeletingAll] = useState(false);

  // Hardware & Models dialog
  const [info, setInfo] = useState<PhotoStudioInfoResponse | null>(null);
  const [hardwareOpen, setHardwareOpen] = useState(false);
  const [promptModelId, setPromptModelId] = useState<string | null>(null);

  // Draft controls
  const [enhanceState, setEnhanceState] = useState<PhotoStudioEnhanceState>(DEFAULT_ENHANCE_STATE);
  const [autoEnhanceEnabled, setAutoEnhanceEnabled] = useState(false);
  const [autoEnhanceState, setAutoEnhanceState] = useState<PhotoStudioAutoEnhanceState>(DEFAULT_AUTO_ENHANCE_STATE);
  const [dslrEnabled, setDslrEnabled] = useState(false);
  const [dslrState, setDslrState] = useState<PhotoStudioDslrLookState>(DEFAULT_DSLR_LOOK_STATE);
  const [dslrEffectivePreset, setDslrEffectivePreset] = useState<DslrPreset | null>(null);
  const [dslrExportNote, setDslrExportNote] = useState<string | null>(null);
  const [skyNotice, setSkyNotice] = useState<string | null>(null);
  const [skyReplacedNote, setSkyReplacedNote] = useState<string | null>(null);
  const [skyReplaceActive, setSkyReplaceActive] = useState(false);
  const [skyReplaceState, setSkyReplaceState] = useState<PhotoStudioSkyReplaceState>(DEFAULT_SKY_REPLACE_STATE);
  const [compareFullRes, setCompareFullRes] = useState(false);
  const [backgroundState, setBackgroundState] = useState<PhotoStudioBackgroundState>(DEFAULT_BACKGROUND_STATE);
  const [bgToolMode, setBgToolMode] = useState<'background' | 'magic_eraser'>('background');
  const [brushMode, setBrushMode] = useState<'add' | 'erase' | 'none'>('none');
  const [brushSize, setBrushSize] = useState(20);
  const [strokeCount, setStrokeCount] = useState(0);
  const [suggestions, setSuggestions] = useState<PhotoDistractionSuggestion[]>([]);

  // Face & Retouch state
  const [faceState, setFaceState] = useState<PhotoStudioFaceState>(DEFAULT_FACE_STATE);
  const [retouchState, setRetouchState] = useState<PhotoStudioRetouchState>(DEFAULT_RETOUCH_STATE);
  const [retouchTouched, setRetouchTouched] = useState(false);
  const [faceTouched, setFaceTouched] = useState(false);
  const [detectedFaces, setDetectedFaces] = useState<PhotoFaceDetection[]>([]);
  const [detectingFaces, setDetectingFaces] = useState(false);
  const [faceCompares, setFaceCompares] = useState<FaceCompareItem[]>([]);

  // Live preview & ETA
  const [previewDataUrl, setPreviewDataUrl] = useState<string | null>(null);
  const [previewAiNote, setPreviewAiNote] = useState<string | null>(null);
  const [estimate, setEstimate] = useState<{ estimated_seconds: number; device_label: string } | null>(null);

  // Active background job polling (for Upscale 2x/4x or manual Queued run)
  const [activeJob, setActiveJob] = useState<PhotoStudioJobStatus | null>(null);

  // Part C states: Passport, Privacy, Restore, Creative & Batch
  const [passportState, setPassportState] = useState<PhotoStudioPassportState>(DEFAULT_PASSPORT_STATE);
  const [privacyState, setPrivacyState] = useState<PhotoStudioPrivacyState>(DEFAULT_PRIVACY_STATE);
  const [restoreState, setRestoreState] = useState<PhotoStudioRestoreState>(DEFAULT_RESTORE_STATE);
  const [creativeState, setCreativeState] = useState<PhotoStudioCreativeState>(DEFAULT_CREATIVE_STATE);
  const [exifSummary, setExifSummary] = useState<PhotoExifSummary | null>(null);
  const [privacyBrushActive, setPrivacyBrushActive] = useState(false);
  const [restoreBrushActive, setRestoreBrushActive] = useState(false);
  const [batchPhotos, setBatchPhotos] = useState<ImageToolsItem[]>([]);
  const [batchStatus, setBatchStatus] = useState<PhotoBatchJobStatus | null>(null);

  // Export popover state
  const [exportAnchor, setExportAnchor] = useState<HTMLElement | null>(null);
  const [exportFormat, setExportFormat] = useState<'png' | 'jpg' | 'webp'>('jpg');
  const [exportQuality, setExportQuality] = useState(92);

  // Mobile drawers
  const [mobileHistoryOpen, setMobileHistoryOpen] = useState(false);
  const [mobileToolsOpen, setMobileToolsOpen] = useState(false);

  const refreshInfo = useCallback(async () => {
    try {
      const data = await getPhotoStudioInfo();
      setInfo(data);
    } catch {
      // Ignore info refresh transient error
    }
  }, []);

  useEffect(() => {
    void refreshInfo();
  }, [refreshInfo]);

  const buildOpPayload = useCallback(
    (sourceImageId: string, forApply = false): Record<string, unknown> => {
      if (activeTab === 'face') {
        return {
          image_id: sourceImageId,
          mode: 'face',
          face: {
            ...faceState,
            include_face_compares: true,
          },
        };
      }
      if (activeTab === 'retouch') {
        return {
          image_id: sourceImageId,
          mode: 'retouch',
          retouch: retouchState,
        };
      }
      if (activeTab === 'passport') {
        return {
          image_id: sourceImageId,
          mode: 'passport',
          passport: {
            preset:
              passportState.preset === 'custom_mm' || passportState.preset === 'custom_px'
                ? 'custom'
                : passportState.preset,
            width_mm: passportState.preset === 'custom_mm' ? passportState.width_mm : null,
            height_mm: passportState.preset === 'custom_mm' ? passportState.height_mm : null,
            width_px: passportState.preset === 'custom_px' ? passportState.width_px : null,
            height_px: passportState.preset === 'custom_px' ? passportState.height_px : null,
            dpi: passportState.dpi,
            bg_choice: passportState.bg_choice,
            target_kb: passportState.target_kb,
          },
        };
      }
      if (activeTab === 'privacy') {
        const bUrl = privacyBrushActive ? brushCanvasRef.current?.exportMaskDataUrl('erase') ?? null : null;
        return {
          image_id: sourceImageId,
          mode: 'privacy',
          privacy: {
            ...privacyState,
            mask_data_url: bUrl,
          },
        };
      }
      if (activeTab === 'restore') {
        const bUrl = restoreBrushActive ? brushCanvasRef.current?.exportMaskDataUrl('erase') ?? null : null;
        return {
          image_id: sourceImageId,
          mode: 'restore',
          restore: {
            ...restoreState,
            mask_data_url: bUrl,
          },
        };
      }
      if (activeTab === 'creative') {
        return {
          image_id: sourceImageId,
          mode: 'creative',
          creative: {
            ...creativeState,
            watermark_text: creativeState.watermark_text.trim() || null,
          },
        };
      }
      if (activeTab === 'enhance' && skyReplaceActive) {
        return {
          image_id: sourceImageId,
          mode: 'sky_replace',
          full_res: forApply ? true : compareFullRes,
          sky_replace: skyReplaceState,
        };
      }
      if (
        activeTab === 'enhance' &&
        (dslrEnabled || dslrState.detail_enhance_enabled || dslrState.nature_vivid_enabled || dslrState.enable_dehaze)
      ) {
        return {
          image_id: sourceImageId,
          mode: 'dslr_look',
          full_res: forApply ? true : compareFullRes,
          dslr_look: {
            ...dslrState,
            strength: dslrEnabled ? dslrState.strength : 0,
            show_texture_heatmap: forApply ? false : dslrState.show_texture_heatmap,
            tile_size: enhanceState.tile_size,
            max_longest_side: enhanceState.max_longest_side,
          },
        };
      }
      if (activeTab === 'enhance' && autoEnhanceEnabled) {
        return {
          image_id: sourceImageId,
          mode: 'auto_enhance',
          auto_enhance: autoEnhanceState,
        };
      }
      if (activeTab === 'background') {
        if (bgToolMode === 'magic_eraser') {
          const maskUrl = brushCanvasRef.current?.exportMaskDataUrl('erase');
          return {
            image_id: sourceImageId,
            mode: 'magic_eraser',
            magic_eraser: maskUrl ? { mask_b64: maskUrl } : null,
          };
        }
        const addUrl = brushCanvasRef.current?.exportMaskDataUrl('add') ?? null;
        const eraseUrl = brushCanvasRef.current?.exportMaskDataUrl('erase') ?? null;
        return {
          image_id: sourceImageId,
          mode: 'background',
          background: {
            ...backgroundState,
            add_mask_b64: addUrl,
            erase_mask_b64: eraseUrl,
          },
        };
      }
      return {
        image_id: sourceImageId,
        mode: 'enhance',
        enhance: forApply ? enhanceState : enhanceState,
      };
    },
    [
      activeTab,
      autoEnhanceEnabled,
      autoEnhanceState,
      dslrEnabled,
      dslrState,
      skyReplaceActive,
      skyReplaceState,
      compareFullRes,
      backgroundState,
      bgToolMode,
      creativeState,
      enhanceState,
      faceState,
      passportState,
      privacyBrushActive,
      privacyState,
      restoreBrushActive,
      restoreState,
      retouchState,
    ],
  );

  const hasNonDefaultEnhance = useMemo(
    () =>
      skyReplaceActive ||
      dslrEnabled ||
      dslrState.detail_enhance_enabled ||
      dslrState.nature_vivid_enabled ||
      dslrState.enable_dehaze ||
      autoEnhanceEnabled ||
      JSON.stringify(enhanceState) !== JSON.stringify(DEFAULT_ENHANCE_STATE),
    [
      skyReplaceActive,
      dslrEnabled,
      dslrState.detail_enhance_enabled,
      dslrState.nature_vivid_enabled,
      dslrState.enable_dehaze,
      autoEnhanceEnabled,
      enhanceState,
    ],
  );
  const hasNonDefaultBackground = useMemo(
    () => JSON.stringify(backgroundState) !== JSON.stringify(DEFAULT_BACKGROUND_STATE) || strokeCount > 0,
    [backgroundState, strokeCount],
  );

  const commitVersion = useCallback(
    (resItem: PhotoStudioResultItem) => {
      setVersions((prev) => [...prev.slice(0, versionIndex + 1), resItem]);
      setVersionIndex((idx) => idx + 1);
      setEnhanceState(DEFAULT_ENHANCE_STATE);
      setAutoEnhanceEnabled(false);
      setDslrEnabled(false);
      setDslrState((prev) => ({
        ...prev,
        detail_enhance_enabled: false,
        show_texture_heatmap: false,
        enable_dehaze: false,
        dehaze_strength: 0,
        nature_vivid_enabled: false,
      }));
      setDslrEffectivePreset(null);
      setSkyReplaceActive(false);
      setSkyReplaceState(DEFAULT_SKY_REPLACE_STATE);
      setSkyNotice(typeof resItem.meta?.sky_notice === 'string' ? resItem.meta.sky_notice : null);
      if (typeof resItem.meta?.sky_replaced_note === 'string') {
        setSkyReplacedNote(resItem.meta.sky_replaced_note);
      }
      setDslrExportNote(typeof resItem.meta?.export_note === 'string' ? resItem.meta.export_note : null);
      setBackgroundState(DEFAULT_BACKGROUND_STATE);
      setFaceTouched(false);
      setRetouchTouched(false);
      setPreviewDataUrl(null);
      setPreviewAiNote(resItem.ai_note ?? null);
      if (Array.isArray(resItem.meta?.face_compares)) {
        setFaceCompares(resItem.meta.face_compares as FaceCompareItem[]);
      }
      brushCanvasRef.current?.clearStrokes();
      setSuggestions([]);
      void refreshInfo();
    },
    [refreshInfo, versionIndex],
  );

  // Debounced reduced-resolution preview & ETA
  useEffect(() => {
    if (!currentVersion || (activeTab !== 'enhance' && activeTab !== 'background' && activeTab !== 'face' && activeTab !== 'retouch')) {
      return;
    }
    if (activeTab === 'enhance' && !hasNonDefaultEnhance) {
      setPreviewDataUrl(null);
      setPreviewAiNote(currentVersion.ai_note ?? null);
    }
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      const payload = buildOpPayload(currentVersion.image_id);
      try {
        const est = await estimatePhotoStudioOp(payload, controller.signal);
        setEstimate(est);
      } catch {
        // Ignore abort
      }
      if (activeTab === 'enhance' && !hasNonDefaultEnhance) {
        return;
      }
      if (activeTab === 'background' && bgToolMode === 'background' && !hasNonDefaultBackground) {
        return;
      }
      if (activeTab === 'background' && bgToolMode === 'magic_eraser' && strokeCount === 0) {
        return;
      }
      if (activeTab === 'face' && !faceTouched) {
        return;
      }
      if (activeTab === 'retouch' && !retouchTouched) {
        return;
      }
      try {
        const prev = await previewPhotoStudioOp(payload, controller.signal);
        setPreviewDataUrl(prev.preview_data_url);
        setPreviewAiNote(prev.ai_note ?? null);
        const effP = prev.meta?.effective_preset;
        setDslrEffectivePreset(effP === 'natural' || effP === 'portrait' || effP === 'landscape' ? effP : null);
        setSkyNotice(typeof prev.meta?.sky_notice === 'string' ? prev.meta.sky_notice : null);
        setSkyReplacedNote(
          typeof prev.meta?.sky_replaced_note === 'string'
            ? prev.meta.sky_replaced_note
            : typeof currentVersion.meta?.sky_replaced_note === 'string'
              ? String(currentVersion.meta.sky_replaced_note)
              : null,
        );
        if (typeof prev.meta?.export_note === 'string') {
          setDslrExportNote(prev.meta.export_note);
        }
        if (Array.isArray(prev.meta?.face_compares)) {
          setFaceCompares(prev.meta.face_compares as FaceCompareItem[]);
        }
      } catch (err) {
        if (err instanceof ApiError && err.code === 'MODEL_NOT_DOWNLOADED') {
          const mid = typeof err.details?.model_id === 'string' ? err.details.model_id : null;
          setPromptModelId(mid);
          setHardwareOpen(true);
        }
      }
    }, 260);
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [
    activeTab,
    bgToolMode,
    buildOpPayload,
    currentVersion,
    faceTouched,
    hasNonDefaultBackground,
    hasNonDefaultEnhance,
    retouchTouched,
    strokeCount,
  ]);

  // Poll queued job progress
  useEffect(() => {
    if (!activeJob || (activeJob.status !== 'queued' && activeJob.status !== 'running')) return;
    const timer = window.setInterval(async () => {
      try {
        const st = await getPhotoStudioJobStatus(activeJob.job_id);
        setActiveJob(st);
        if (st.status === 'done' && st.result) {
          commitVersion(st.result);
          showToast('Photo Studio operation applied.', 'success');
        } else if (st.status === 'error' && st.error) {
          if (st.error.code === 'MODEL_NOT_DOWNLOADED') {
            const mid = typeof st.error.details?.model_id === 'string' ? st.error.details.model_id : null;
            setPromptModelId(mid);
            setHardwareOpen(true);
          }
          showToast(st.error.message, 'error');
        } else if (st.status === 'cancelled') {
          showToast('Job cancelled.', 'info');
        }
      } catch {
        setActiveJob(null);
      }
    }, 400);
    return () => window.clearInterval(timer);
  }, [activeJob, commitVersion, showToast]);

  // Poll sequential Batch job progress
  useEffect(() => {
    if (!batchStatus || (batchStatus.status !== 'queued' && batchStatus.status !== 'running')) return;
    const timer = window.setInterval(async () => {
      try {
        const next = await getPhotoBatchStatus(batchStatus.batch_id);
        setBatchStatus(next);
        if (next.status === 'done') {
          showToast(`Batch finished: ${next.succeeded} succeeded, ${next.failed} failed.`, 'success');
        } else if (next.status === 'cancelled') {
          showToast('Batch cancelled.', 'info');
        }
      } catch {
        setBatchStatus(null);
      }
    }, 450);
    return () => window.clearInterval(timer);
  }, [batchStatus, showToast]);

  // Keyboard Undo / Redo
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && ['INPUT', 'TEXTAREA'].includes(target.tagName)) return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) {
          if (versionIndex < versions.length - 1) {
            setVersionIndex((i) => i + 1);
            setPreviewDataUrl(null);
          }
        } else if (versionIndex > 0) {
          setVersionIndex((i) => i - 1);
          setPreviewDataUrl(null);
        }
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
        e.preventDefault();
        if (versionIndex < versions.length - 1) {
          setVersionIndex((i) => i + 1);
          setPreviewDataUrl(null);
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [versionIndex, versions.length]);

  const handleUpload = async (fileList: FileList | File[]) => {
    const files = Array.from(fileList);
    if (files.length === 0) return;
    try {
      setBusyMessage('Uploading & validating photo...');
      const res = await uploadPhotoStudioFiles(files, { keepExif, keepUntilDeleted });
      setBatchPhotos((prev) => {
        const seen = new Set(prev.map((x) => x.image_id));
        const additions = res.items.filter((x) => !seen.has(x.image_id));
        return [...prev, ...additions].slice(0, 50);
      });
      const first = res.items[0];
      if (first) {
        setVersions([first]);
        setVersionIndex(0);
        setEnhanceState(DEFAULT_ENHANCE_STATE);
        setAutoEnhanceEnabled(false);
        setBackgroundState(DEFAULT_BACKGROUND_STATE);
        setFaceState(DEFAULT_FACE_STATE);
        setRetouchState(DEFAULT_RETOUCH_STATE);
        setDetectedFaces([]);
        setFaceCompares([]);
        setExifSummary(null);
        setPrivacyBrushActive(false);
        setRestoreBrushActive(false);
        setFaceTouched(false);
        setRetouchTouched(false);
        setPreviewDataUrl(null);
        setSuggestions([]);
        brushCanvasRef.current?.clearStrokes();
      }
      showToast(`Loaded ${res.items.length} photo(s) locally in Photo Studio.`, 'success');
    } catch (err) {
      showToast(err instanceof ApiError ? err.message : 'Photo upload failed.', 'error');
    } finally {
      setBusyMessage(null);
    }
  };

  const handleApply = async (useQueuedWorker = false) => {
    if (!currentVersion) return;
    const payload = buildOpPayload(currentVersion.image_id);
    if (payload.mode === 'magic_eraser' && !payload.magic_eraser) {
      showToast('Paint over an object with the Magic Eraser brush first.', 'warning');
      return;
    }

    // Use queued worker automatically for 2x/4x upscaling or when explicitly queued
    const shouldQueue =
      useQueuedWorker ||
      (payload.mode === 'enhance' && enhanceState.upscale_scale > 1) ||
      (payload.mode === 'auto_enhance' && autoEnhanceState.enable_upscale);

    try {
      if (shouldQueue) {
        const job = await enqueuePhotoStudioJob(payload);
        setActiveJob(job);
        return;
      }
      setBusyMessage('Applying full-resolution edit...');
      const result = await applyPhotoStudioOp(payload);
      commitVersion(result);
      showToast('Applied edit & saved undoable revision.', 'success');
    } catch (err) {
      if (err instanceof ApiError && err.code === 'MODEL_NOT_DOWNLOADED') {
        const mid = typeof err.details?.model_id === 'string' ? err.details.model_id : null;
        setPromptModelId(mid);
        setHardwareOpen(true);
      } else {
        showToast(err instanceof ApiError ? err.message : 'Failed to apply edit.', 'error');
      }
    } finally {
      setBusyMessage(null);
    }
  };

  const handleDiscard = () => {
    setEnhanceState(DEFAULT_ENHANCE_STATE);
    setAutoEnhanceEnabled(false);
    setBackgroundState(DEFAULT_BACKGROUND_STATE);
    setFaceState(DEFAULT_FACE_STATE);
    setRetouchState(DEFAULT_RETOUCH_STATE);
    setFaceTouched(false);
    setRetouchTouched(false);
    setFaceCompares([]);
    setPreviewDataUrl(null);
    setPreviewAiNote(currentVersion?.ai_note ?? null);
    setSuggestions([]);
    brushCanvasRef.current?.clearStrokes();
    setBrushMode('none');
    showToast('Draft changes discarded.', 'info');
  };

  const handleDetectFaces = async () => {
    if (!currentVersion) return;
    setDetectingFaces(true);
    try {
      const res = await detectPhotoFaces(currentVersion.image_id);
      setDetectedFaces(res.faces);
      showToast(
        res.count > 0 ? `Detected ${res.count} face(s) & eye landmarks.` : 'No face found in this photo.',
        res.count > 0 ? 'success' : 'warning',
      );
    } catch (err) {
      showToast(err instanceof ApiError ? err.message : 'Face detection failed.', 'error');
    } finally {
      setDetectingFaces(false);
    }
  };

  const handleDownload = (fmt: 'png' | 'jpg' | 'webp' = exportFormat, q = exportQuality) => {
    if (!currentVersion) return;
    const url = getPhotoStudioDownloadUrl(currentVersion.image_id, {
      format: fmt,
      quality: q,
      name: currentVersion.display_name,
    });
    const a = document.createElement('a');
    a.href = url;
    a.download = currentVersion.display_name || `photo.${fmt}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setExportAnchor(null);
  };

  const handleDeleteNow = async () => {
    if (deletingAll) return;
    setDeletingAll(true);
    try {
      await queryClient.cancelQueries();
      await deleteAllSessionFiles();
      queryClient.clear();
      setVersions([]);
      setVersionIndex(-1);
      setPreviewDataUrl(null);
      setActiveJob(null);
      resetDocument();
      showToast('All session photos permanently deleted.', 'success');
    } catch (err) {
      if (err instanceof ApiError && (err.code === 'INVALID_SESSION' || err.code === 'FILE_NOT_FOUND')) {
        setVersions([]);
        setVersionIndex(-1);
        setPreviewDataUrl(null);
        resetDocument();
      } else {
        showToast(err instanceof ApiError ? err.message : 'Delete failed.', 'error');
      }
    } finally {
      setDeletingAll(false);
    }
  };

  const historyDrawerContent = (
    <Box sx={{ p: 1.5, height: '100%', display: 'flex', flexDirection: 'column', gap: 1 }}>
      <Typography variant="subtitle2" fontWeight={700} sx={{ display: 'flex', alignItems: 'center', gap: 0.75 }}>
        <HistoryIcon fontSize="small" color="primary" />
        Version History ({versions.length})
      </Typography>
      <List dense sx={{ flex: 1, overflowY: 'auto' }}>
        {versions.map((v, idx) => (
          <ListItemButton
            key={v.image_id}
            selected={idx === versionIndex}
            data-testid={`photo-history-item-${idx}`}
            onClick={() => {
              setVersionIndex(idx);
              setPreviewDataUrl(null);
              setMobileHistoryOpen(false);
            }}
            sx={{ borderRadius: 1.5, mb: 0.5, minHeight: 44 }}
          >
            <ListItemText
              primary={idx === 0 ? 'Original Upload' : `v${idx}: ${v.op?.replace(/^photo_studio_/, '') || 'Edit'}`}
              secondary={`${v.width}×${v.height} • ${(v.size_bytes / 1024).toFixed(1)} KB`}
            />
          </ListItemButton>
        ))}
      </List>
    </Box>
  );

  const rightPanelContent = (
    <Box sx={{ height: '100%', display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
      <Tabs
        value={activeTab}
        onChange={(_, v) => {
          setActiveTab(v as PhotoStudioTabId);
          setBrushMode('none');
        }}
        variant="scrollable"
        scrollButtons="auto"
        sx={{ borderBottom: 1, borderColor: 'divider', minHeight: 44 }}
      >
        {PHOTO_TABS.map((t) => (
          <Tab
            key={t.id}
            value={t.id}
            label={t.label}
            data-testid={`photo-tab-${t.id}`}
            sx={{ minHeight: 44, minWidth: 68, px: 1.25, fontSize: '0.76rem', textTransform: 'none', fontWeight: 600 }}
          />
        ))}
      </Tabs>

      <Box sx={{ flex: 1, overflowY: 'auto', p: 1.5 }}>
        {activeTab === 'enhance' && currentVersion && (
          <EnhanceTabPanel
            value={enhanceState}
            onChange={setEnhanceState}
            autoEnhanceEnabled={autoEnhanceEnabled}
            onToggleAutoEnhance={(enabled) => {
              setAutoEnhanceEnabled(enabled);
              if (enabled) setDslrEnabled(false);
            }}
            autoEnhanceState={autoEnhanceState}
            onChangeAutoEnhanceState={setAutoEnhanceState}
            dslrEnabled={dslrEnabled}
            onToggleDslr={(enabled) => {
              setDslrEnabled(enabled);
              setDslrEffectivePreset(null);
              if (enabled) setAutoEnhanceEnabled(false);
            }}
            dslrState={dslrState}
            onChangeDslrState={(next) => {
              setDslrState(next);
              setDslrEffectivePreset(null);
            }}
            dslrEffectivePreset={dslrEffectivePreset}
            skyNotice={skyNotice}
            skyReplaceActive={skyReplaceActive}
            onToggleSkyReplace={(active) => {
              setSkyReplaceActive(active);
              if (active) {
                setDslrEnabled(false);
                setAutoEnhanceEnabled(false);
              }
            }}
            skyReplaceState={skyReplaceState}
            onChangeSkyReplaceState={setSkyReplaceState}
            estimate={estimate}
            onReset={() => {
              setEnhanceState(DEFAULT_ENHANCE_STATE);
              setAutoEnhanceEnabled(false);
              setDslrEnabled(false);
              setDslrState(DEFAULT_DSLR_LOOK_STATE);
              setDslrEffectivePreset(null);
              setSkyReplaceActive(false);
              setSkyReplaceState(DEFAULT_SKY_REPLACE_STATE);
              setSkyNotice(null);
              setDslrExportNote(null);
            }}
          />
        )}

        {activeTab === 'face' && currentVersion && (
          <FaceTabPanel
            value={faceState}
            onChange={(next) => {
              setFaceState(next);
              setFaceTouched(true);
            }}
            faces={detectedFaces}
            detecting={detectingFaces}
            onDetectFaces={handleDetectFaces}
            faceCompares={faceCompares}
          />
        )}

        {activeTab === 'retouch' && currentVersion && (
          <RetouchTabPanel
            value={retouchState}
            onChange={(next) => {
              setRetouchState(next);
              setRetouchTouched(true);
            }}
            faces={detectedFaces}
          />
        )}

        {activeTab === 'background' && currentVersion && (
          <BackgroundTabPanel
            value={backgroundState}
            onChange={setBackgroundState}
            bgToolMode={bgToolMode}
            onChangeBgToolMode={setBgToolMode}
            brushMode={brushMode}
            onChangeBrushMode={setBrushMode}
            brushSize={brushSize}
            onChangeBrushSize={setBrushSize}
            strokeCount={strokeCount}
            onUndoStroke={() => brushCanvasRef.current?.undoStroke()}
            onClearStrokes={() => brushCanvasRef.current?.clearStrokes()}
            onUploadCustomBg={async (file) => {
              const up = await uploadPhotoStudioFiles([file]);
              if (up.items[0]) {
                setBackgroundState((prev) => ({
                  ...prev,
                  action: 'replace',
                  replace_mode: 'image',
                  bg_image_id: up.items[0].image_id,
                }));
                showToast('Loaded custom backdrop photo.', 'success');
              }
            }}
            onSuggestDistractions={async () => {
              try {
                const res = await detectPhotoDistractions(currentVersion.image_id);
                setSuggestions(res.suggestions);
                showToast(`Detected ${res.suggestions.length} small distraction spot(s).`, 'info');
              } catch (err) {
                showToast(err instanceof ApiError ? err.message : 'Distraction scan failed.', 'error');
              }
            }}
            suggestions={suggestions}
            onApplySuggestion={(sg) => {
              setBrushMode('erase');
              brushCanvasRef.current?.stampRectStroke(sg, 'erase');
            }}
          />
        )}

        {activeTab === 'passport' && currentVersion && (
          <PassportTabPanel
            state={passportState}
            disabled={Boolean(busyMessage)}
            hasActivePhoto={Boolean(currentVersion)}
            lastMeta={currentVersion.meta ?? null}
            onChange={setPassportState}
            onApply={() => void handleApply(false)}
            onDownloadTargetKb={async (kb) => {
              try {
                setBusyMessage(`Compressing passport JPEG <= ${kb} KB...`);
                const payload = buildOpPayload(currentVersion.image_id, true);
                payload.passport = { ...(payload.passport as Record<string, unknown>), target_kb: kb };
                const { blob, bytes } = await downloadPassportTargetKb(payload);
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = `passport_${kb}kb.jpg`;
                document.body.appendChild(a);
                a.click();
                a.remove();
                URL.revokeObjectURL(url);
                showToast(`Downloaded ${(bytes / 1024).toFixed(1)} KB passport JPEG.`, 'success');
              } catch (err) {
                showToast(err instanceof ApiError ? err.message : 'Target KB export failed.', 'error');
              } finally {
                setBusyMessage(null);
              }
            }}
            onDownloadSheet={async (opts) => {
              try {
                setBusyMessage('Generating printable passport sheet...');
                const { blob, meta } = await generatePassportSheet({
                  image_id: currentVersion.image_id,
                  sheet_size: opts.sheet_size,
                  copies: opts.copies,
                  cut_lines: opts.cut_lines,
                  dpi: passportState.dpi,
                  output_format: opts.output_format,
                });
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = `passport_sheet_${opts.sheet_size}.${opts.output_format}`;
                document.body.appendChild(a);
                a.click();
                a.remove();
                URL.revokeObjectURL(url);
                showToast(`Exported ${String(meta.placed_copies ?? opts.copies)}-copy print sheet.`, 'success');
              } catch (err) {
                showToast(err instanceof ApiError ? err.message : 'Print sheet failed.', 'error');
              } finally {
                setBusyMessage(null);
              }
            }}
          />
        )}

        {activeTab === 'privacy' && currentVersion && (
          <PrivacyTabPanel
            state={privacyState}
            faces={detectedFaces}
            exifSummary={exifSummary}
            brushDrawingActive={privacyBrushActive}
            brushSize={brushSize}
            disabled={Boolean(busyMessage)}
            hasActivePhoto={Boolean(currentVersion)}
            onChange={setPrivacyState}
            onDetectFaces={() => void handleDetectFaces()}
            onToggleBrush={(active) => {
              setPrivacyBrushActive(active);
              setBrushMode(active ? 'erase' : 'none');
            }}
            onBrushSizeChange={setBrushSize}
            onApplyPrivacy={() => void handleApply(false)}
            onInspectExif={async () => {
              try {
                const summary = await inspectPhotoExif(currentVersion.image_id);
                setExifSummary(summary);
                showToast(`Found ${summary.total_tags} EXIF tag(s).`, 'info');
              } catch (err) {
                showToast(err instanceof ApiError ? err.message : 'EXIF inspect failed.', 'error');
              }
            }}
            onCleanExif={async (opts) => {
              try {
                setBusyMessage('Cleaning EXIF metadata...');
                const cleaned = await cleanPhotoExif({ image_id: currentVersion.image_id, ...opts });
                commitVersion(cleaned);
                const summary = await inspectPhotoExif(cleaned.image_id);
                setExifSummary(summary);
                showToast('Saved metadata-cleaned photo revision.', 'success');
              } catch (err) {
                showToast(err instanceof ApiError ? err.message : 'EXIF clean failed.', 'error');
              } finally {
                setBusyMessage(null);
              }
            }}
          />
        )}

        {activeTab === 'restore' && currentVersion && (
          <RestoreTabPanel
            state={restoreState}
            brushDrawingActive={restoreBrushActive}
            brushSize={brushSize}
            disabled={Boolean(busyMessage)}
            hasActivePhoto={Boolean(currentVersion)}
            onChange={setRestoreState}
            onToggleBrush={(active) => {
              setRestoreBrushActive(active);
              setBrushMode(active ? 'erase' : 'none');
            }}
            onBrushSizeChange={setBrushSize}
            onDetectScratches={async () => {
              try {
                const res = await detectPhotoScratches(currentVersion.image_id);
                setRestoreBrushActive(true);
                setBrushMode('erase');
                showToast(`Detected ${res.scratch_pixels} scratch pixel(s). Use brush or Auto-detect to repair.`, 'info');
              } catch (err) {
                showToast(err instanceof ApiError ? err.message : 'Scratch scan failed.', 'error');
              }
            }}
            onApplyRestore={() => void handleApply(false)}
          />
        )}

        {activeTab === 'creative' && currentVersion && (
          <CreativeTabPanel
            state={creativeState}
            uploadedPhotos={batchPhotos.length > 0 ? batchPhotos : [currentVersion]}
            disabled={Boolean(busyMessage)}
            hasActivePhoto={Boolean(currentVersion)}
            onChange={setCreativeState}
            onApplyCreative={() => void handleApply(false)}
            onOpenInImageStudio={async () => {
              try {
                const studioImg = await sendPhotoStudioToImageStudio(currentVersion.image_id);
                setPendingStudioImage(studioImg);
                setWorkspaceMode('image');
              } catch (err) {
                showToast(err instanceof ApiError ? err.message : 'Failed to open in Image Studio.', 'error');
              }
            }}
            onCreateCollage={async (opts) => {
              try {
                setBusyMessage('Building collage / contact sheet...');
                const ids = (batchPhotos.length > 0 ? batchPhotos : [currentVersion]).map((p) => p.image_id);
                const { blob } = await createPhotoCollage({
                  image_ids: ids,
                  cols: opts.cols,
                  tile_w: opts.tile_w,
                  tile_h: opts.tile_h,
                  gap_px: opts.gap_px,
                  bg_color: '#ffffff',
                  as_pdf: opts.as_pdf,
                });
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = opts.as_pdf ? 'photo_contact_sheet.pdf' : 'photo_collage.jpg';
                document.body.appendChild(a);
                a.click();
                a.remove();
                URL.revokeObjectURL(url);
                showToast('Exported collage.', 'success');
              } catch (err) {
                showToast(err instanceof ApiError ? err.message : 'Collage export failed.', 'error');
              } finally {
                setBusyMessage(null);
              }
            }}
          />
        )}

        {activeTab === 'batch' && (
          <BatchTabPanel
            photos={batchPhotos.length > 0 ? batchPhotos : currentVersion ? [currentVersion] : []}
            batchStatus={batchStatus}
            disabled={Boolean(busyMessage)}
            onUploadBatchFiles={async (files) => {
              try {
                setBusyMessage(`Uploading ${files.length} photo(s) for batch...`);
                const up = await uploadPhotoStudioFiles(Array.from(files), { keepExif: false, keepUntilDeleted });
                setBatchPhotos((prev) => {
                  const seen = new Set(prev.map((x) => x.image_id));
                  return [...prev, ...up.items.filter((x) => !seen.has(x.image_id))].slice(0, 50);
                });
                showToast(`Added ${up.items.length} photo(s) to Batch queue.`, 'success');
              } catch (err) {
                showToast(err instanceof ApiError ? err.message : 'Batch upload failed.', 'error');
              } finally {
                setBusyMessage(null);
              }
            }}
            onRemovePhoto={(id) => setBatchPhotos((prev) => prev.filter((p) => p.image_id !== id))}
            onStartBatch={async (payload) => {
              try {
                const started = await startPhotoBatch(payload);
                setBatchStatus(started);
              } catch (err) {
                showToast(err instanceof ApiError ? err.message : 'Failed to start batch.', 'error');
              }
            }}
            onCancelBatch={async () => {
              if (!batchStatus) return;
              try {
                const st = await cancelPhotoBatch(batchStatus.batch_id);
                setBatchStatus(st);
              } catch {
                // ignore
              }
            }}
            onDownloadZip={() => {
              if (!batchStatus) return;
              const a = document.createElement('a');
              a.href = getPhotoBatchZipUrl(batchStatus.batch_id);
              a.download = 'photo_studio_batch.zip';
              document.body.appendChild(a);
              a.click();
              a.remove();
            }}
          />
        )}
      </Box>

      {currentVersion && ['enhance', 'background', 'face', 'retouch'].includes(activeTab) && (
        <Stack spacing={1} sx={{ p: 1.5, borderTop: 1, borderColor: 'divider', bgcolor: 'background.paper' }}>
          <Stack direction="row" spacing={1}>
            <Button
              variant="outlined"
              color="inherit"
              startIcon={<CloseIcon />}
              onClick={handleDiscard}
              disabled={Boolean(busyMessage)}
              data-testid="photo-discard-btn"
              sx={{ minHeight: 44, flex: 1 }}
            >
              Discard
            </Button>
            {dslrExportNote && (
              <Alert severity="info" sx={{ py: 0.25, fontSize: '0.75rem' }} data-testid="photo-export-upscale-note">
                {dslrExportNote}
              </Alert>
            )}
            <Button
              variant="contained"
              startIcon={<CheckIcon />}
              onClick={() => void handleApply(false)}
              disabled={Boolean(busyMessage)}
              data-testid="photo-apply-btn"
              sx={{ minHeight: 44, flex: 1.25 }}
            >
              Apply
            </Button>
          </Stack>
          <Stack direction="row" spacing={0.75}>
            <Button
              size="small"
              variant="text"
              onClick={() => void handleApply(true)}
              data-testid="photo-queue-job-btn"
              fullWidth
              sx={{ minHeight: 36 }}
            >
              Run in Queue
            </Button>
            <Button
              size="small"
              variant="text"
              startIcon={<PhotoSizeSelectLargeOutlinedIcon />}
              onClick={async () => {
                await sendPhotoStudioToImageTools(currentVersion.image_id);
                setWorkspaceMode('image-tools');
                showToast('Handed off photo to Image Tools.', 'success');
              }}
              sx={{ minHeight: 36 }}
              fullWidth
            >
              Image Tools
            </Button>
            <Button
              size="small"
              variant="text"
              startIcon={<BrushOutlinedIcon />}
              onClick={async () => {
                const studioImg = await sendPhotoStudioToImageStudio(currentVersion.image_id);
                setPendingStudioImage(studioImg);
                setWorkspaceMode('image');
              }}
              sx={{ minHeight: 36 }}
              fullWidth
            >
              Studio
            </Button>
            <Button
              size="small"
              variant="text"
              startIcon={<PictureAsPdfOutlinedIcon />}
              onClick={async () => {
                const pdf = await sendPhotoStudioToPdf(currentVersion.image_id);
                loadInitialVersion(pdf, currentVersion.display_name || 'photo.pdf');
                showToast('Sent photo to PDF Editor.', 'success');
              }}
              sx={{ minHeight: 36 }}
              fullWidth
            >
              PDF
            </Button>
          </Stack>
        </Stack>
      )}
    </Box>
  );

  const showBrushCanvas = Boolean(
    currentVersion &&
      ((activeTab === 'background' && (bgToolMode === 'magic_eraser' || brushMode !== 'none')) ||
        (activeTab === 'privacy' && privacyBrushActive && privacyState.action !== 'faces') ||
        (activeTab === 'restore' && restoreBrushActive)),
  );

  return (
    <Box
      data-testid="photo-studio-workspace"
      sx={{
        height: '100dvh',
        maxWidth: '100vw',
        overflowX: 'clip',
        display: 'flex',
        flexDirection: 'column',
        bgcolor: 'background.default',
      }}
    >
      <input
        ref={fileInputRef}
        type="file"
        multiple
        accept={ACCEPTED_PHOTO_TYPES}
        data-testid="photo-studio-upload-input"
        hidden
        onChange={(e) => {
          if (e.target.files) void handleUpload(e.target.files);
          e.target.value = '';
        }}
      />

      {/* Top AppBar */}
      <AppBar position="static" color="inherit" elevation={0} sx={{ borderBottom: 1, borderColor: 'divider' }}>
        <Toolbar sx={{ gap: { xs: 0.5, sm: 1 }, minHeight: 54, px: { xs: 0.75, sm: 2 }, flexWrap: 'wrap' }}>
          <Stack direction="row" spacing={0.75} alignItems="center" sx={{ mr: { xs: 'auto', md: 1 } }}>
            <AutoFixHighOutlinedIcon color="primary" fontSize="small" />
            <Typography variant="subtitle1" fontWeight={700} noWrap>
              Photo Studio
            </Typography>
          </Stack>

          <AppModeTabs />
          <Box sx={{ flex: 1, display: { xs: 'none', lg: 'block' } }} />

          <Stack direction="row" spacing={0.5} alignItems="center" flexWrap="wrap">
            <Button
              size="small"
              variant="outlined"
              startIcon={<MemoryIcon />}
              onClick={() => {
                setPromptModelId(null);
                setHardwareOpen(true);
              }}
              data-testid="hardware-models-btn"
              sx={{ minHeight: 40 }}
            >
              {isMobile ? 'Models' : 'Hardware & Models'}
            </Button>

            {currentVersion && (
              <>
                <Tooltip title="Undo (Ctrl+Z)">
                  <span>
                    <IconButton
                      size="small"
                      disabled={versionIndex <= 0}
                      onClick={() => {
                        setVersionIndex((i) => Math.max(0, i - 1));
                        setPreviewDataUrl(null);
                      }}
                      data-testid="photo-undo-btn"
                      aria-label="Undo photo edit"
                      sx={{ minWidth: 44, minHeight: 44 }}
                    >
                      <UndoIcon fontSize="small" />
                    </IconButton>
                  </span>
                </Tooltip>
                <Tooltip title="Redo (Ctrl+Y)">
                  <span>
                    <IconButton
                      size="small"
                      disabled={versionIndex >= versions.length - 1}
                      onClick={() => {
                        setVersionIndex((i) => Math.min(versions.length - 1, i + 1));
                        setPreviewDataUrl(null);
                      }}
                      data-testid="photo-redo-btn"
                      aria-label="Redo photo edit"
                      sx={{ minWidth: 44, minHeight: 44 }}
                    >
                      <RedoIcon fontSize="small" />
                    </IconButton>
                  </span>
                </Tooltip>
                <Button
                  size="small"
                  variant="contained"
                  startIcon={<DownloadOutlinedIcon />}
                  data-testid="photo-export-btn"
                  onClick={(e) => setExportAnchor(e.currentTarget)}
                  sx={{ minHeight: 40 }}
                >
                  {isMobile ? 'Save' : 'Export'}
                </Button>
                <Tooltip title="Delete my photos now">
                  <IconButton
                    size="small"
                    color="error"
                    onClick={() => void handleDeleteNow()}
                    disabled={deletingAll}
                    data-testid="delete-now-btn"
                    aria-label="Delete session files now"
                    sx={{ minWidth: 44, minHeight: 44 }}
                  >
                    <DeleteForeverOutlinedIcon fontSize="small" />
                  </IconButton>
                </Tooltip>
              </>
            )}

            <IconButton
              size="small"
              onClick={toggleTheme}
              aria-label="Toggle theme"
              sx={{ minWidth: 44, minHeight: 44 }}
            >
              {themeMode === 'light' ? <DarkModeOutlinedIcon fontSize="small" /> : <LightModeOutlinedIcon fontSize="small" />}
            </IconButton>
            <IconButton
              size="small"
              onClick={() => setHelpOpen(true)}
              aria-label="Open help"
              sx={{ minWidth: 44, minHeight: 44 }}
            >
              <HelpOutlineOutlinedIcon fontSize="small" />
            </IconButton>
          </Stack>
        </Toolbar>
        {busyMessage && <LinearProgress />}
      </AppBar>

      {/* Active Queued Job Progress Banner */}
      {activeJob && (activeJob.status === 'queued' || activeJob.status === 'running') && (
        <Paper
          square
          elevation={0}
          sx={{ px: 2, py: 1, borderBottom: 1, borderColor: 'divider', bgcolor: 'action.hover' }}
          data-testid="photo-job-banner"
        >
          <Stack direction="row" spacing={2} alignItems="center">
            <Typography variant="caption" fontWeight={700}>
              {activeJob.status.toUpperCase()}: {activeJob.stage} ({activeJob.progress}%) • {activeJob.device}
            </Typography>
            <Box sx={{ flex: 1 }}>
              <LinearProgress variant="determinate" value={activeJob.progress} />
            </Box>
            <Button
              size="small"
              color="error"
              variant="outlined"
              startIcon={<StopCircleOutlinedIcon />}
              data-testid="photo-job-cancel-btn"
              onClick={async () => {
                const st = await cancelPhotoStudioJob(activeJob.job_id);
                setActiveJob(st);
              }}
              sx={{ minHeight: 34 }}
            >
              Cancel
            </Button>
          </Stack>
        </Paper>
      )}

      {/* Body */}
      {!currentVersion ? (
        <Box sx={{ flex: 1, display: 'flex', alignItems: 'center', justifyContent: 'center', p: { xs: 2, sm: 4 }, overflowY: 'auto' }}>
          <Paper
            elevation={dragging ? 6 : 2}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              void handleUpload(e.dataTransfer.files);
            }}
            sx={{
              width: '100%',
              maxWidth: 620,
              p: { xs: 3, sm: 4.5 },
              textAlign: 'center',
              border: 2,
              borderStyle: 'dashed',
              borderColor: dragging ? 'primary.main' : 'divider',
              borderRadius: 3,
            }}
          >
            <AutoFixHighOutlinedIcon color="primary" sx={{ fontSize: 52, mb: 1 }} />
            <Typography variant="h5" fontWeight={700} gutterBottom>
              Photo Studio (100% Local AI)
            </Typography>
            <Typography variant="body2" color="text.secondary" sx={{ mb: 2.5 }}>
              Enhance, upscale 2×/4×, remove/blur backgrounds, and erase objects cleanly with open-source local models.
              No photos leave your computer.
            </Typography>
            {dslrExportNote && (
              <Alert severity="info" sx={{ py: 0.25, fontSize: '0.75rem' }} data-testid="photo-export-upscale-note">
                {dslrExportNote}
              </Alert>
            )}
            <Button
              variant="contained"
              size="large"
              startIcon={<CloudUploadOutlinedIcon />}
              data-testid="photo-studio-choose-btn"
              onClick={() => fileInputRef.current?.click()}
              sx={{ minHeight: 48, px: 4 }}
            >
              Choose Photo
            </Button>
            <Stack direction="row" spacing={1} flexWrap="wrap" justifyContent="center" sx={{ mt: 2 }}>
              <FormControlLabel
                control={<Checkbox size="small" checked={keepExif} onChange={(e) => setKeepExif(e.target.checked)} />}
                label={<Typography variant="caption">Keep non-GPS EXIF</Typography>}
              />
              <FormControlLabel
                control={<Checkbox size="small" checked={keepUntilDeleted} onChange={(e) => setKeepUntilDeleted(e.target.checked)} />}
                label={<Typography variant="caption">Keep locally until deleted</Typography>}
              />
            </Stack>
          </Paper>
        </Box>
      ) : (
        <Box sx={{ flex: 1, minHeight: 0, display: 'flex' }}>
          {/* Desktop Left Version History */}
          {!isMobile && (
            <Box sx={{ width: 225, borderRight: 1, borderColor: 'divider', bgcolor: 'background.paper', overflow: 'hidden' }}>
              {historyDrawerContent}
            </Box>
          )}

          {/* Center Preview + Quick Action Chips */}
          <Box sx={{ flex: 1, minWidth: 0, p: { xs: 1, sm: 2 }, display: 'flex', flexDirection: 'column', gap: 1.25, overflow: 'hidden' }}>
            {/* Quick-action chips */}
            <Stack direction="row" spacing={0.75} sx={{ overflowX: 'auto', pb: 0.5 }} alignItems="center">
              <Chip
                label="Make it DSLR"
                size="small"
                color="primary"
                variant={dslrEnabled ? 'filled' : 'outlined'}
                clickable
                data-testid="chip-make-it-dslr"
                onClick={() => {
                  setActiveTab('enhance');
                  setAutoEnhanceEnabled(false);
                  setDslrEnabled(true);
                  setDslrEffectivePreset(null);
                }}
                sx={{ minHeight: 32 }}
              />
              <Chip
                label="Auto Enhance"
                size="small"
                color="primary"
                variant={autoEnhanceEnabled ? 'filled' : 'outlined'}
                clickable
                data-testid="chip-auto-enhance"
                onClick={() => {
                  setActiveTab('enhance');
                  setAutoEnhanceEnabled(true);
                }}
                sx={{ minHeight: 32 }}
              />
              <Chip
                label="Upscale 2×"
                size="small"
                clickable
                data-testid="chip-upscale-2x"
                onClick={() => {
                  setActiveTab('enhance');
                  setAutoEnhanceEnabled(false);
                  setEnhanceState((prev) => ({ ...prev, upscale_scale: 2 }));
                }}
                sx={{ minHeight: 32 }}
              />
              <Chip
                label="Upscale 4×"
                size="small"
                clickable
                data-testid="chip-upscale-4x"
                onClick={() => {
                  setActiveTab('enhance');
                  setAutoEnhanceEnabled(false);
                  setEnhanceState((prev) => ({ ...prev, upscale_scale: 4 }));
                }}
                sx={{ minHeight: 32 }}
              />
              <Chip
                label="Face HD"
                size="small"
                clickable
                data-testid="chip-face-hd"
                onClick={() => {
                  setActiveTab('face');
                  setFaceState((prev) => ({ ...prev, action: 'restore' }));
                  setFaceTouched(true);
                }}
                sx={{ minHeight: 32 }}
              />
              <Chip
                label="Clean Skin"
                size="small"
                clickable
                data-testid="chip-clean-skin"
                onClick={() => {
                  setActiveTab('retouch');
                  setRetouchTouched(true);
                }}
                sx={{ minHeight: 32 }}
              />
              <Chip
                label="Remove Background"
                size="small"
                clickable
                data-testid="chip-remove-bg"
                onClick={() => {
                  setActiveTab('background');
                  setBgToolMode('background');
                  setBackgroundState((prev) => ({ ...prev, action: 'remove', replace_mode: 'transparent' }));
                }}
                sx={{ minHeight: 32 }}
              />
              <Chip
                label="Blur Background"
                size="small"
                clickable
                data-testid="chip-blur-bg"
                onClick={() => {
                  setActiveTab('background');
                  setBgToolMode('background');
                  setBackgroundState((prev) => ({ ...prev, action: 'replace', replace_mode: 'blur' }));
                }}
                sx={{ minHeight: 32 }}
              />
              <Chip
                label="Remove Object"
                size="small"
                clickable
                data-testid="chip-remove-object"
                onClick={() => {
                  setActiveTab('background');
                  setBgToolMode('magic_eraser');
                  setBrushMode('erase');
                }}
                sx={{ minHeight: 32 }}
              />
              <Chip
                label="Passport Photo"
                size="small"
                clickable
                data-testid="chip-passport-photo"
                onClick={() => setActiveTab('passport')}
                sx={{ minHeight: 32 }}
              />
              <Chip
                label="Blur Faces"
                size="small"
                clickable
                data-testid="chip-blur-faces"
                onClick={() => {
                  setActiveTab('privacy');
                  setPrivacyState((prev) => ({ ...prev, action: 'faces' }));
                }}
                sx={{ minHeight: 32 }}
              />
              <Chip
                label="Restore Old Photo"
                size="small"
                clickable
                data-testid="chip-restore-photo"
                onClick={() => setActiveTab('restore')}
                sx={{ minHeight: 32 }}
              />
              <Chip
                label="Creative Look"
                size="small"
                clickable
                data-testid="chip-creative-look"
                onClick={() => setActiveTab('creative')}
                sx={{ minHeight: 32 }}
              />
              <Chip
                label="Batch"
                size="small"
                clickable
                data-testid="chip-batch-mode"
                onClick={() => setActiveTab('batch')}
                sx={{ minHeight: 32 }}
              />
            </Stack>

            {detectedFaces.length > 0 && (activeTab === 'face' || activeTab === 'retouch') && (
              <Alert severity="success" sx={{ py: 0.25 }} data-testid="detected-faces-banner">
                Detected {detectedFaces.length} numbered face box(es):{' '}
                {detectedFaces
                  .map(
                    (f) =>
                      `#${f.index} (${Math.round(f.bbox.width * currentVersion.width)}×${Math.round(f.bbox.height * currentVersion.height)} px)`,
                  )
                  .join(', ')}
              </Alert>
            )}

            {/* AI Details Transparency Notice */}
            {(dslrExportNote || previewAiNote || currentVersion.ai_note) && (
              <Alert severity="info" sx={{ py: 0.25 }} data-testid="photo-ai-note-alert">
                {dslrExportNote || previewAiNote || currentVersion.ai_note}
              </Alert>
            )}

            <Box sx={{ flex: 1, minHeight: 0, display: 'flex', alignItems: 'center', justifyContent: 'center', overflow: 'hidden' }}>
              {showBrushCanvas ? (
                <MaskBrushCanvas
                  ref={brushCanvasRef}
                  imageUrl={getPhotoStudioDownloadUrl(currentVersion.image_id, { inline: true })}
                  imageWidth={currentVersion.width}
                  imageHeight={currentVersion.height}
                  brushMode={brushMode}
                  brushSize={brushSize}
                  suggestions={suggestions}
                  onStrokesChange={setStrokeCount}
                />
              ) : (
                <BeforeAfterSlider
                  beforeUrl={getPhotoStudioDownloadUrl(originalVersion?.image_id || currentVersion.image_id, { inline: true })}
                  afterUrl={
                    previewDataUrl ||
                    (currentVersion.image_id !== originalVersion?.image_id
                      ? getPhotoStudioDownloadUrl(currentVersion.image_id, { inline: true })
                      : null)
                  }
                  fullResAfterUrl={
                    previewDataUrl
                      ? previewDataUrl
                      : currentVersion.image_id !== originalVersion?.image_id
                        ? getPhotoStudioDownloadUrl(currentVersion.image_id, { inline: true })
                        : null
                  }
                  beforeLabel={`Original (${originalVersion?.width}×${originalVersion?.height})`}
                  afterLabel={previewDataUrl ? 'Live Preview' : `Applied (${currentVersion.width}×${currentVersion.height})`}
                  skyReplacedNote={
                    skyReplacedNote ||
                    (typeof currentVersion.meta?.sky_replaced_note === 'string' ? currentVersion.meta.sky_replaced_note : null)
                  }
                  onCompare100Change={setCompareFullRes}
                />
              )}
            </Box>
          </Box>

          {/* Desktop Right Panel */}
          {!isMobile && (
            <Box sx={{ width: 356, borderLeft: 1, borderColor: 'divider', bgcolor: 'background.paper', overflow: 'hidden' }}>
              {rightPanelContent}
            </Box>
          )}
        </Box>
      )}

      {/* Mobile Bottom Nav & Drawers */}
      {isMobile && currentVersion && (
        <>
          <Paper elevation={3} sx={{ borderTop: 1, borderColor: 'divider' }}>
            <BottomNavigation showLabels sx={{ height: 56 }}>
              <BottomNavigationAction
                label="History"
                icon={<Badge badgeContent={versions.length} color="primary"><HistoryIcon /></Badge>}
                data-testid="photo-mobile-history-btn"
                onClick={() => setMobileHistoryOpen(true)}
                sx={{ minWidth: 44, minHeight: 44 }}
              />
              <BottomNavigationAction
                label="Tools"
                icon={<TuneIcon />}
                data-testid="photo-mobile-tools-btn"
                onClick={() => setMobileToolsOpen(true)}
                sx={{ minWidth: 44, minHeight: 44 }}
              />
              <BottomNavigationAction
                label="Export"
                icon={<DownloadOutlinedIcon />}
                data-testid="photo-mobile-export-btn"
                onClick={(e) => setExportAnchor(e.currentTarget)}
                sx={{ minWidth: 44, minHeight: 44 }}
              />
            </BottomNavigation>
          </Paper>

          <Drawer anchor="left" open={mobileHistoryOpen} onClose={() => setMobileHistoryOpen(false)} PaperProps={{ sx: { width: 260 } }}>
            {historyDrawerContent}
          </Drawer>

          <Drawer
            anchor="bottom"
            open={mobileToolsOpen}
            onClose={() => setMobileToolsOpen(false)}
            PaperProps={{ sx: { maxHeight: '82dvh', borderTopLeftRadius: 16, borderTopRightRadius: 16 } }}
          >
            {rightPanelContent}
          </Drawer>
        </>
      )}

      {/* Export Popover */}
      <Popover
        open={Boolean(exportAnchor)}
        anchorEl={exportAnchor}
        onClose={() => setExportAnchor(null)}
        anchorOrigin={{ vertical: 'bottom', horizontal: 'right' }}
      >
        <Box sx={{ p: 2, width: 250 }} data-testid="photo-export-popover">
          <Stack spacing={1.5}>
            <Typography variant="subtitle2" fontWeight={700}>
              Export Photo
            </Typography>
            <FormControl size="small" fullWidth>
              <InputLabel>Format</InputLabel>
              <Select
                label="Format"
                value={exportFormat}
                data-testid="photo-export-format-select"
                onChange={(e) => setExportFormat(e.target.value as 'png' | 'jpg' | 'webp')}
              >
                <MenuItem value="jpg">JPEG (.jpg)</MenuItem>
                <MenuItem value="png">PNG (.png — keeps alpha)</MenuItem>
                <MenuItem value="webp">WebP (.webp)</MenuItem>
              </Select>
            </FormControl>
            {exportFormat !== 'png' && (
              <Box>
                <Typography variant="caption">Quality: {exportQuality}%</Typography>
                <Slider
                  size="small"
                  min={10}
                  max={100}
                  value={exportQuality}
                  onChange={(_, v) => setExportQuality(v as number)}
                />
              </Box>
            )}
            {dslrExportNote && (
              <Alert severity="info" sx={{ py: 0.25, fontSize: '0.75rem' }} data-testid="photo-export-upscale-note">
                {dslrExportNote}
              </Alert>
            )}
            <Button
              variant="contained"
              startIcon={<DownloadOutlinedIcon />}
              data-testid="photo-export-download-btn"
              onClick={() => handleDownload(exportFormat, exportQuality)}
              sx={{ minHeight: 44 }}
            >
              Download {exportFormat.toUpperCase()}
            </Button>
          </Stack>
        </Box>
      </Popover>

      <HardwareModelsDialog
        open={hardwareOpen}
        onClose={() => setHardwareOpen(false)}
        info={info}
        highlightModelId={promptModelId}
        onRefreshInfo={refreshInfo}
        onToast={showToast}
      />

      <FooterNotice />
    </Box>
  );
}
