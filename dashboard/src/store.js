import { create } from 'zustand'

const API = 'http://localhost:8000'

export const useStore = create((set, get) => ({
  bags: [],
  selectedBag: null,
  frameIdx: 0,
  inferResult: null,
  bagDetail: null,
  plusceneEntry: null,
  rightSeaterEntry: null,
  metrics: null,
  health: null,
  loading: false,
  inferLoading: false,
  ragLoading: false,
  ragQuery: '',
  ragAnswer: '',
  activePanel: 'scene',

  fetchHealth: async () => {
    const r = await fetch(`${API}/health`)
    const data = await r.json()
    set({ health: data })
  },

  fetchBags: async () => {
    set({ loading: true })
    const r = await fetch(`${API}/bags`)
    const data = await r.json()
    set({ bags: data.bags, loading: false })
    if (data.bags.length > 0 && !get().selectedBag) {
      get().selectBag(data.bags[0])
    }
  },

  selectBag: async (bag) => {
    set({ selectedBag: bag, frameIdx: 0, inferResult: null })
    get().fetchBagDetail(bag.bag_id)
    get().runInfer(bag.bag_id, 0)
  },

  fetchBagDetail: async (bag_id) => {
    const [bagR, psR, rsR] = await Promise.all([
      fetch(`${API}/bags/${bag_id}`),
      fetch(`${API}/pluscene/${bag_id}`),
      fetch(`${API}/rightseater/${bag_id}`),
    ])
    const bagDetail = await bagR.json()
    const plusceneEntry = psR.ok ? await psR.json() : null
    const rightSeaterEntry = rsR.ok ? await rsR.json() : null
    set({ bagDetail, plusceneEntry, rightSeaterEntry })
  },

  runInfer: async (bag_id, frame_idx) => {
    set({ inferLoading: true })
    try {
      const r = await fetch(`${API}/reflex/infer/${bag_id}?frame_idx=${frame_idx}`)
      const data = await r.json()
      set({ inferResult: data, inferLoading: false })
    } catch (e) {
      set({ inferLoading: false })
    }
  },

  nextFrame: () => {
    const { selectedBag, frameIdx } = get()
    if (!selectedBag) return
    const next = Math.min(frameIdx + 1, selectedBag.n_frames - 1)
    set({ frameIdx: next })
    get().runInfer(selectedBag.bag_id, next)
  },

  prevFrame: () => {
    const { selectedBag, frameIdx } = get()
    if (!selectedBag) return
    const prev = Math.max(frameIdx - 1, 0)
    set({ frameIdx: prev })
    get().runInfer(selectedBag.bag_id, prev)
  },

  fetchMetrics: async () => {
    const [mR, rR] = await Promise.all([
      fetch(`${API}/metrics`),
      fetch(`${API}/reflex/metrics`),
    ])
    const kpis = await mR.json()
    const reflexMetrics = await rR.json()
    set({ metrics: { kpis, reflex: reflexMetrics } })
  },

  queryRag: async (query) => {
    set({ ragLoading: true, ragQuery: query, ragAnswer: '' })
    const r = await fetch(`${API}/rag/query`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, n_results: 3 }),
    })
    const data = await r.json()
    set({ ragAnswer: data.answer, ragLoading: false })
  },

  setActivePanel: (panel) => set({ activePanel: panel }),
}))
