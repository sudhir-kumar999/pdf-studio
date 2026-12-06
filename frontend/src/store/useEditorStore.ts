import { create } from 'zustand';
import type {
  ChatMessageItem,
  ChatToolProposal,
  CropBox,
  FileVersion,
  ImagePlacementDraft,
  ImageToolsTabId,
  ImageVersion,
  NormalizedRect,
  PhotoStudioTabId,
  TextBlockItem,
  TextOverlayPreviewDraft,
  ToastState,
  ToolTabId,
  WorkspaceMode,
  ZoomMode,
} from '../types';

const THEME_STORAGE_KEY = 'pdf-studio-theme';

function loadInitialTheme(): 'light' | 'dark' {
  try {
    const saved = localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === 'dark' || saved === 'light') return saved;
  } catch {
    // Ignore storage access errors
  }
  return 'light';
}

interface EditorState {
  history: FileVersion[];
  historyIndex: number;
  workspaceMode: WorkspaceMode;
  imageToolsTab: ImageToolsTabId;
  photoStudioTab: PhotoStudioTabId;
  pendingStudioImage: ImageVersion | null;
  originalFileName: string | null;
  activeTab: ToolTabId;
  selectedPage: number;
  selectedPages: number[];
  zoom: number;
  zoomMode: ZoomMode;
  viewRotation: number;
  themeMode: 'light' | 'dark';
  searchQuery: string;
  searchOpen: boolean;
  activeMatchGlobalIndex: number;
  commandPaletteOpen: boolean;
  helpOpen: boolean;
  helpTab: 'guide' | 'shortcuts' | 'privacy';
  mobileSheetOpen: boolean;
  mobileThumbnailsOpen: boolean;
  cropMode: boolean;
  cropBox: CropBox;
  clickToEditActive: boolean;
  inPlaceEditActive: boolean;
  selectedTextBlock: TextBlockItem | null;
  selectedBlockTargetBox: NormalizedRect | null;
  selectedBlockPreview: TextOverlayPreviewDraft | null;
  textboxPlacementMode: boolean;
  textboxBox: NormalizedRect;
  textboxDraft: TextOverlayPreviewDraft | null;
  imageDraft: ImagePlacementDraft | null;
  inkDrawMode: boolean;
  inkStrokes: Array<Array<[number, number]>>;
  suggestionDismissed: boolean;
  busyMessage: string | null;
  uploadProgress: number | null;
  toast: ToastState | null;

  loadInitialVersion: (version: FileVersion, fileName?: string) => void;
  pushVersion: (version: FileVersion) => void;
  undo: () => void;
  redo: () => void;
  resetDocument: () => void;
  setWorkspaceMode: (mode: WorkspaceMode) => void;
  setImageToolsTab: (tab: ImageToolsTabId) => void;
  setPhotoStudioTab: (tab: PhotoStudioTabId) => void;
  setPendingStudioImage: (img: ImageVersion | null) => void;
  setActiveTab: (tab: ToolTabId) => void;
  setSelectedPage: (page: number) => void;
  togglePageSelection: (page: number) => void;
  setSelectedPages: (pages: number[]) => void;
  setZoom: (zoom: number) => void;
  setZoomMode: (mode: ZoomMode) => void;
  rotateView: (delta: 90 | -90) => void;
  toggleTheme: () => void;
  setSearchQuery: (q: string) => void;
  setSearchOpen: (open: boolean) => void;
  setActiveMatchGlobalIndex: (idx: number) => void;
  setCommandPaletteOpen: (open: boolean) => void;
  setHelpOpen: (open: boolean, tab?: 'guide' | 'shortcuts' | 'privacy') => void;
  setMobileSheetOpen: (open: boolean) => void;
  setMobileThumbnailsOpen: (open: boolean) => void;
  setCropMode: (enabled: boolean) => void;
  setCropBox: (box: CropBox) => void;
  setClickToEditActive: (enabled: boolean) => void;
  setInPlaceEditActive: (enabled: boolean) => void;
  setSelectedTextBlock: (block: TextBlockItem | null) => void;
  setSelectedBlockTargetBox: (box: NormalizedRect | null) => void;
  setSelectedBlockPreview: (preview: TextOverlayPreviewDraft | null) => void;
  setTextboxPlacementMode: (enabled: boolean) => void;
  setTextboxBox: (box: NormalizedRect) => void;
  setTextboxDraft: (draft: TextOverlayPreviewDraft | null) => void;
  setImageDraft: (draft: ImagePlacementDraft | null) => void;
  setInkDrawMode: (enabled: boolean) => void;
  addInkStroke: (stroke: Array<[number, number]>) => void;
  clearInkStrokes: () => void;
  dismissSuggestion: () => void;
  setBusyMessage: (msg: string | null) => void;
  setUploadProgress: (pct: number | null) => void;
  showToast: (message: string, severity?: ToastState['severity']) => void;
  clearToast: () => void;
  chatOpen: boolean;
  chatMessages: ChatMessageItem[];
  chatDraftQuestion: string | null;
  chatConsentAcked: boolean;
  setChatOpen: (open: boolean) => void;
  setChatDraftQuestion: (question: string | null) => void;
  addChatMessage: (msg: ChatMessageItem) => void;
  updateChatMessage: (id: string, patch: Partial<ChatMessageItem>) => void;
  updateToolProposalStatus: (messageId: string, status: ChatToolProposal['status']) => void;
  clearChatMessages: () => void;
  ackChatConsent: () => void;
}

export const useEditorStore = create<EditorState>((set) => ({
  history: [],
  historyIndex: -1,
  workspaceMode: 'pdf',
  imageToolsTab: 'compress',
  photoStudioTab: 'enhance',
  pendingStudioImage: null,
  originalFileName: null,
  activeTab: 'view',
  selectedPage: 1,
  selectedPages: [1],
  zoom: 1,
  zoomMode: 'fit-width',
  viewRotation: 0,
  themeMode: loadInitialTheme(),
  searchQuery: '',
  searchOpen: false,
  activeMatchGlobalIndex: 0,
  commandPaletteOpen: false,
  helpOpen: false,
  helpTab: 'guide',
  mobileSheetOpen: false,
  mobileThumbnailsOpen: false,
  cropMode: false,
  cropBox: { x: 0.08, y: 0.08, width: 0.84, height: 0.84 },
  clickToEditActive: false,
  inPlaceEditActive: false,
  selectedTextBlock: null,
  selectedBlockTargetBox: null,
  selectedBlockPreview: null,
  textboxPlacementMode: false,
  textboxBox: { x: 0.12, y: 0.18, width: 0.55, height: 0.14 },
  textboxDraft: null,
  imageDraft: null,
  inkDrawMode: false,
  inkStrokes: [],
  suggestionDismissed: false,
  busyMessage: null,
  uploadProgress: null,
  toast: null,
  chatOpen: false,
  chatMessages: [],
  chatDraftQuestion: null,
  chatConsentAcked: false,

  loadInitialVersion: (version, fileName) =>
    set({
      history: [version],
      historyIndex: 0,
      workspaceMode: 'pdf',
  imageToolsTab: 'compress',
  photoStudioTab: 'enhance',
  pendingStudioImage: null,
      originalFileName: fileName || 'document.pdf',
      activeTab: 'view',
      selectedPage: 1,
      selectedPages: [1],
      viewRotation: 0,
      searchQuery: '',
      activeMatchGlobalIndex: 0,
      cropMode: false,
      suggestionDismissed: false,
      uploadProgress: null,
      chatMessages: [],
    }),

  pushVersion: (version) =>
    set((state) => {
      const nextHistory = state.history.slice(0, state.historyIndex + 1);
      nextHistory.push(version);
      const clampedPage = Math.min(state.selectedPage, version.page_count);
      const clampedSelection = state.selectedPages.filter((p) => p <= version.page_count);
      return {
        history: nextHistory,
        historyIndex: nextHistory.length - 1,
        selectedPage: Math.max(1, clampedPage),
        selectedPages: clampedSelection.length > 0 ? clampedSelection : [Math.max(1, clampedPage)],
        cropMode: false,
        selectedTextBlock: null,
        selectedBlockTargetBox: null,
        selectedBlockPreview: null,
        imageDraft: null,
        textboxPlacementMode: false,
        inkDrawMode: false,
        inkStrokes: [],
      };
    }),

  undo: () =>
    set((state) => {
      if (state.historyIndex <= 0) return state;
      const nextIdx = state.historyIndex - 1;
      const target = state.history[nextIdx];
      const clampedPage = Math.min(state.selectedPage, target.page_count);
      return {
        historyIndex: nextIdx,
        selectedPage: Math.max(1, clampedPage),
        selectedPages: [Math.max(1, clampedPage)],
        cropMode: false,
        selectedTextBlock: null,
        selectedBlockTargetBox: null,
        selectedBlockPreview: null,
        imageDraft: null,
        textboxPlacementMode: false,
        inkDrawMode: false,
        inkStrokes: [],
      };
    }),

  redo: () =>
    set((state) => {
      if (state.historyIndex >= state.history.length - 1) return state;
      const nextIdx = state.historyIndex + 1;
      const target = state.history[nextIdx];
      const clampedPage = Math.min(state.selectedPage, target.page_count);
      return {
        historyIndex: nextIdx,
        selectedPage: Math.max(1, clampedPage),
        selectedPages: [Math.max(1, clampedPage)],
        cropMode: false,
        selectedTextBlock: null,
        selectedBlockTargetBox: null,
        selectedBlockPreview: null,
        imageDraft: null,
        textboxPlacementMode: false,
        inkDrawMode: false,
        inkStrokes: [],
      };
    }),

  resetDocument: () =>
    set({
      history: [],
      historyIndex: -1,
      originalFileName: null,
      activeTab: 'view',
      selectedPage: 1,
      selectedPages: [1],
      searchQuery: '',
      searchOpen: false,
      activeMatchGlobalIndex: 0,
      cropMode: false,
      clickToEditActive: false,
      selectedTextBlock: null,
      selectedBlockTargetBox: null,
      selectedBlockPreview: null,
      textboxPlacementMode: false,
      textboxDraft: null,
      imageDraft: null,
      inkDrawMode: false,
      inkStrokes: [],
      suggestionDismissed: false,
      busyMessage: null,
      uploadProgress: null,
      mobileSheetOpen: false,
      mobileThumbnailsOpen: false,
      chatOpen: false,
      chatMessages: [],
      chatDraftQuestion: null,
    }),

  setWorkspaceMode: (workspaceMode) => set({ workspaceMode }),
  setImageToolsTab: (imageToolsTab) => set({ imageToolsTab }),
  setPhotoStudioTab: (photoStudioTab) => set({ photoStudioTab }),
  setPendingStudioImage: (pendingStudioImage) => set({ pendingStudioImage }),
  setActiveTab: (activeTab) =>
    set((state) => ({
      activeTab,
      cropMode: activeTab === 'pages' ? state.cropMode : false,
      clickToEditActive: activeTab === 'text' ? state.clickToEditActive : false,
      inPlaceEditActive: activeTab === 'text' ? state.inPlaceEditActive : false,
      textboxPlacementMode: activeTab === 'text' ? state.textboxPlacementMode : false,
      ...(activeTab === 'text' ? {} : { selectedBlockTargetBox: null, selectedBlockPreview: null }),
      imageDraft: activeTab === 'images' ? state.imageDraft : null,
      inkDrawMode: activeTab === 'annotate' ? state.inkDrawMode : false,
    })),
  setSelectedPage: (page) => set({ selectedPage: page, selectedPages: [page] }),
  togglePageSelection: (page) =>
    set((state) => {
      const exists = state.selectedPages.includes(page);
      if (exists && state.selectedPages.length === 1) {
        return state;
      }
      const next = exists
        ? state.selectedPages.filter((p) => p !== page)
        : [...state.selectedPages, page].sort((a, b) => a - b);
      return { selectedPages: next, selectedPage: page };
    }),
  setSelectedPages: (pages) =>
    set({
      selectedPages: pages.length > 0 ? pages : [1],
      selectedPage: pages[0] ?? 1,
    }),

  setZoom: (zoom) =>
    set({
      zoom: Math.min(4, Math.max(0.25, Number(zoom.toFixed(2)))),
      zoomMode: 'custom',
    }),
  setZoomMode: (zoomMode) => set({ zoomMode }),
  rotateView: (delta) =>
    set((state) => ({
      viewRotation: (state.viewRotation + delta + 360) % 360,
    })),

  toggleTheme: () =>
    set((state) => {
      const next = state.themeMode === 'light' ? 'dark' : 'light';
      try {
        localStorage.setItem(THEME_STORAGE_KEY, next);
      } catch {
        // Ignore storage errors
      }
      return { themeMode: next };
    }),

  setSearchQuery: (searchQuery) => set({ searchQuery, activeMatchGlobalIndex: 0 }),
  setSearchOpen: (searchOpen) => set({ searchOpen }),
  setActiveMatchGlobalIndex: (activeMatchGlobalIndex) => set({ activeMatchGlobalIndex }),
  setCommandPaletteOpen: (commandPaletteOpen) => set({ commandPaletteOpen }),
  setHelpOpen: (helpOpen, tab) =>
    set((state) => ({ helpOpen, helpTab: tab ?? state.helpTab })),
  setMobileSheetOpen: (mobileSheetOpen) => set({ mobileSheetOpen }),
  setMobileThumbnailsOpen: (mobileThumbnailsOpen) => set({ mobileThumbnailsOpen }),
  setCropMode: (cropMode) => set({ cropMode }),
  setCropBox: (cropBox) => set({ cropBox }),
      setClickToEditActive: (clickToEditActive) =>
        set((state) => ({
          clickToEditActive,
          inPlaceEditActive: clickToEditActive ? false : state.inPlaceEditActive,
        })),
      setInPlaceEditActive: (inPlaceEditActive) =>
        set((state) => ({
          inPlaceEditActive,
          clickToEditActive: inPlaceEditActive ? false : state.clickToEditActive,
          selectedTextBlock: inPlaceEditActive ? state.selectedTextBlock : null,
        })),
      setSelectedTextBlock: (selectedTextBlock) =>
        set({
          selectedTextBlock,
          selectedBlockTargetBox: selectedTextBlock ? { ...selectedTextBlock.bbox } : null,
          selectedBlockPreview: null,
        }),
      setSelectedBlockTargetBox: (selectedBlockTargetBox) => set({ selectedBlockTargetBox }),
      setSelectedBlockPreview: (selectedBlockPreview) => set({ selectedBlockPreview }),
      setTextboxPlacementMode: (textboxPlacementMode) => set({ textboxPlacementMode }),
      setTextboxBox: (textboxBox) => set({ textboxBox }),
      setTextboxDraft: (textboxDraft) => set({ textboxDraft }),
  setImageDraft: (imageDraft) => set({ imageDraft }),
  setInkDrawMode: (inkDrawMode) => set({ inkDrawMode }),
  addInkStroke: (stroke) =>
    set((state) => ({ inkStrokes: [...state.inkStrokes, stroke] })),
  clearInkStrokes: () => set({ inkStrokes: [] }),
  dismissSuggestion: () => set({ suggestionDismissed: true }),
  setBusyMessage: (busyMessage) => set({ busyMessage }),
  setUploadProgress: (uploadProgress) => set({ uploadProgress }),
  showToast: (message, severity = 'info') =>
    set({ toast: { id: Date.now(), message, severity } }),
  clearToast: () => set({ toast: null }),
  setChatOpen: (chatOpen) => set({ chatOpen }),
  setChatDraftQuestion: (chatDraftQuestion) => set({ chatDraftQuestion }),
  addChatMessage: (msg) =>
    set((state) => ({ chatMessages: [...state.chatMessages, msg] })),
  updateChatMessage: (id, patch) =>
    set((state) => ({
      chatMessages: state.chatMessages.map((m) => (m.id === id ? { ...m, ...patch } : m)),
    })),
  updateToolProposalStatus: (messageId, status) =>
    set((state) => ({
      chatMessages: state.chatMessages.map((m) =>
        m.id === messageId && m.toolProposal
          ? { ...m, toolProposal: { ...m.toolProposal, status } }
          : m,
      ),
    })),
  clearChatMessages: () => set({ chatMessages: [] }),
  ackChatConsent: () => set({ chatConsentAcked: true }),
}));
