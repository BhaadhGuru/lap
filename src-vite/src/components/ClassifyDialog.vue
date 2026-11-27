<template>
  <ModalDialog
    title="Classify Library"
    :width="540"
    :height="480"
    position-key="classify-dialog"
    @cancel="close"
  >
    <div class="flex flex-col flex-1 min-h-0 overflow-hidden select-none space-y-3">
      <!-- Description & Mode Info -->
      <section class="rounded-box border border-base-content/10 bg-base-300/20 p-3 shadow-sm text-xs space-y-1">
        <div class="flex items-center justify-between">
          <span class="font-bold text-base-content/80">Auto-Tagging & Visual Classification</span>
          <span v-if="status?.isRunning" class="badge badge-primary badge-xs gap-1 animate-pulse">Running</span>
          <span v-else class="badge badge-ghost badge-xs">Idle</span>
        </div>
        <p class="text-base-content/60">
          Identifies sources (DJI, iPhone, WhatsApp, Screenshot), DJI QuickShots moves, and content tags using rules & zero-shot CLIP vision. Never moves or alters files.
        </p>
      </section>

      <!-- Live Progress Bar when Running -->
      <section v-if="status?.isRunning || progress.phase === 'running'" class="rounded-box border border-primary/20 bg-primary/5 p-3 shadow-sm space-y-2">
        <div class="flex items-center justify-between text-xs">
          <span class="font-semibold text-primary">Classifying Media</span>
          <span class="text-base-content/60 font-mono">{{ progress.current }} / {{ progress.total }}</span>
        </div>
        <progress
          class="progress progress-primary w-full"
          :value="progress.current"
          :max="progress.total || 1"
        ></progress>
        <p v-if="progress.currentFile" class="text-[11px] text-base-content/50 truncate font-mono">
          {{ progress.currentFile }}
        </p>
      </section>

      <!-- Library Stats Overview -->
      <section class="rounded-box border border-base-content/10 bg-base-300/20 p-3 shadow-sm space-y-2 flex-1 overflow-y-auto">
        <div class="text-[10px] uppercase tracking-widest font-bold text-base-content/40">
          Classification Summary
        </div>

        <div class="grid grid-cols-3 gap-2 text-center">
          <div class="bg-base-200/50 rounded-box p-2 border border-base-content/5">
            <div class="text-xs text-base-content/40">Total Files</div>
            <div class="text-sm font-bold text-base-content/80">{{ status?.totalFiles || 0 }}</div>
          </div>
          <div class="bg-base-200/50 rounded-box p-2 border border-base-content/5">
            <div class="text-xs text-base-content/40">Classified</div>
            <div class="text-sm font-bold text-success">{{ status?.classifiedFiles || 0 }}</div>
          </div>
          <div class="bg-base-200/50 rounded-box p-2 border border-base-content/5">
            <div class="text-xs text-base-content/40">Vision / Rules</div>
            <div class="text-sm font-bold text-info">
              {{ status?.visionCount || 0 }} / {{ status?.rulesCount || 0 }}
            </div>
          </div>
        </div>

        <!-- Sources Breakdown -->
        <div v-if="status?.sources && Object.keys(status.sources).length" class="space-y-1 pt-1">
          <div class="text-[10px] uppercase tracking-wider font-semibold text-base-content/40">Sources</div>
          <div class="flex flex-wrap gap-1">
            <span
              v-for="(count, src) in status.sources"
              :key="src"
              class="badge badge-sm badge-outline gap-1 border-base-content/10 bg-base-100/50 text-[11px]"
            >
              <span class="font-medium">{{ src }}:</span>
              <span class="font-bold text-primary">{{ count }}</span>
            </span>
          </div>
        </div>

        <!-- DJI Shots Breakdown -->
        <div v-if="status?.djiShots && Object.keys(status.djiShots).length" class="space-y-1 pt-1">
          <div class="text-[10px] uppercase tracking-wider font-semibold text-base-content/40">DJI Shots</div>
          <div class="flex flex-wrap gap-1">
            <span
              v-for="(count, shot) in status.djiShots"
              :key="shot"
              class="badge badge-sm badge-outline gap-1 border-base-content/10 bg-base-100/50 text-[11px]"
            >
              <span class="font-medium">{{ shot }}:</span>
              <span class="font-bold text-secondary">{{ count }}</span>
            </span>
          </div>
        </div>

        <!-- Content Tags Breakdown -->
        <div v-if="status?.contentTags && Object.keys(status.contentTags).length" class="space-y-1 pt-1">
          <div class="text-[10px] uppercase tracking-wider font-semibold text-base-content/40">Top Content Tags</div>
          <div class="flex flex-wrap gap-1">
            <span
              v-for="(count, tag) in status.contentTags"
              :key="tag"
              class="badge badge-sm badge-outline gap-1 border-base-content/10 bg-base-100/50 text-[11px]"
            >
              <span class="font-medium">{{ tag }}:</span>
              <span class="font-bold text-accent">{{ count }}</span>
            </span>
          </div>
        </div>
      </section>

      <!-- Action Buttons -->
      <div class="flex justify-between items-center pt-2 border-t border-base-content/10 shrink-0">
        <button
          v-if="status?.isRunning"
          type="button"
          class="btn btn-warning btn-sm text-xs"
          @click="handleCancel"
        >
          Cancel Job
        </button>
        <button
          v-else
          type="button"
          class="btn btn-primary btn-sm text-xs gap-1"
          :disabled="loading"
          @click="handleStart"
        >
          <span v-if="loading" class="loading loading-spinner loading-xs"></span>
          Start Classification
        </button>

        <button type="button" class="btn btn-ghost btn-sm text-xs" @click="close">
          Close
        </button>
      </div>
    </div>
  </ModalDialog>
</template>

<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount } from 'vue';
import { listen, type UnlistenFn } from '@tauri-apps/api/event';
import ModalDialog from '@/components/ModalDialog.vue';
import { startClassifyLibrary, cancelClassify, getClassifyStatus } from '@/common/api';

const props = defineProps<{ libraryId: string; albumId?: number | null }>();
const emit = defineEmits(['close', 'done']);

const status = ref<any>(null);
const loading = ref(false);
const progress = ref({
  current: 0,
  total: 0,
  phase: 'idle',
  currentFile: '',
});

let unlistenProgress: UnlistenFn | null = null;
let pollTimer: ReturnType<typeof setInterval> | null = null;

async function refreshStatus() {
  try {
    const s = await getClassifyStatus(props.libraryId);
    if (s) {
      status.value = s;
      if (!s.isRunning && progress.value.phase === 'running') {
        progress.value.phase = 'complete';
      }
    }
  } catch (err) {
    console.error('Failed to get classify status:', err);
  }
}

async function handleStart() {
  loading.value = true;
  try {
    await startClassifyLibrary(props.libraryId, props.albumId ?? null);
    progress.value.phase = 'running';
    await refreshStatus();
  } catch (err) {
    console.error('Failed to start classification:', err);
  } finally {
    loading.value = false;
  }
}

async function handleCancel() {
  try {
    await cancelClassify();
    await refreshStatus();
  } catch (err) {
    console.error('Failed to cancel classification:', err);
  }
}

function close() {
  emit('close');
}

onMounted(async () => {
  await refreshStatus();
  unlistenProgress = await listen<any>('classify-progress', (event) => {
    if (event.payload) {
      progress.value = {
        current: event.payload.current ?? 0,
        total: event.payload.total ?? 0,
        phase: event.payload.phase ?? 'running',
        currentFile: event.payload.current_file ?? '',
      };
      if (event.payload.phase === 'complete' || event.payload.phase === 'cancelled') {
        refreshStatus();
      }
    }
  });

  pollTimer = setInterval(refreshStatus, 3000);
});

onBeforeUnmount(() => {
  if (unlistenProgress) unlistenProgress();
  if (pollTimer) clearInterval(pollTimer);
});
</script>