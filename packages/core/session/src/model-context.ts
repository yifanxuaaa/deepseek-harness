/**
 * Pure model-context projection over a session surface.
 *
 * This module deliberately knows nothing about Cordis, Agents, or UI.  It is
 * the shared piece used by forked continuations and by clients that need to
 * reason about a parent session while its current turn is still open.
 *
 * Surface node numbers are event sequence numbers.  Delta positions, on the
 * other hand, are always ordinals in the current surface; keeping those two
 * coordinate systems separate is what makes replacement deltas safe.
 *
 * @module @deepseek-ai/dsh-session/model-context
 */

import type { Message } from '@deepseek-ai/dsh-llm'
import type { SessionEvent } from './types.ts'
import { deriveEventMessage, isSurfaceEvent } from './surface.ts'

export interface StableStepBoundary {
  readonly turn: number
  readonly step: number
}

export interface ParentContextCursor {
  readonly parentSessionId: string
  readonly surfaceGeneration: number
  /** Canonical event sequence identities of stable surface nodes. */
  readonly stableSurfaceNodes: readonly number[]
  readonly stableStepBoundary?: StableStepBoundary
}

export interface InheritedContextSegment {
  readonly sourceSessionId: string
  readonly sourceGeneration: number
  /** Surface ordinals, inclusive. */
  readonly sourceSurfaceStart: number
  /** Surface ordinals, exclusive. */
  readonly sourceSurfaceEnd: number
  readonly messages: readonly Message[]
}

export interface ModelContextNode {
  /** Ordinal in the current surface, not an event sequence. */
  readonly ordinal: number
  /** Event sequence backing this surface node. */
  readonly eventSeq: number
  readonly message: Message | null
  readonly stable: boolean
}

export interface ModelContextSnapshot {
  readonly parentSessionId: string
  readonly surfaceGeneration: number
  readonly nodes: readonly ModelContextNode[]
  readonly messages: readonly Message[]
  readonly cursor: ParentContextCursor
  readonly stableStepBoundary?: StableStepBoundary
  readonly forkSeed: ForkSeedPlan
}

export type ModelContextDelta =
  | {
    readonly kind: 'noop'
    readonly cursor: ParentContextCursor
  }
  | {
    readonly kind: 'append'
    readonly from: number
    readonly segments: readonly InheritedContextSegment[]
    readonly cursor: ParentContextCursor
  }
  | {
    readonly kind: 'replace'
    /** Surface ordinal at which replacement begins. */
    readonly replaceFrom: number
    readonly segments: readonly InheritedContextSegment[]
    readonly cursor: ParentContextCursor
  }

export interface SessionSurfaceReader {
  readonly id: string
  readonly events: readonly SessionEvent[]
  readonly surface: {
    readonly nodes: readonly number[]
    readonly replaceGeneration: number
  }
  readonly deriveEventMessage: (event: SessionEvent) => Message | null
}

export interface ForkSeedPlan {
  /** Inclusive event sequence, or undefined when no turn has completed. */
  readonly boundarySeq?: number
  readonly seed: readonly SessionEvent[]
  /** Surface ordinal immediately after the seed's visible prefix. */
  readonly surfaceOrdinal: number
}

/** Adapt a live Session without making the projection depend on Session. */
export function sessionSurfaceReader(session: {
  readonly id: string
  readonly events: readonly SessionEvent[]
  readonly surface: { readonly nodes: readonly number[]; readonly replaceGeneration: number }
  deriveEventMessage(event: SessionEvent): Message | null
}): SessionSurfaceReader {
  return {
    id: String(session.id),
    get events() { return session.events },
    get surface() { return session.surface },
    deriveEventMessage: event => deriveEventMessage(event),
  }
}

/**
 * Find the latest balanced turn/end and return a contiguous seed.  An open
 * turn is intentionally excluded; completed steps in that turn are supplied
 * by the inherited projection instead.
 */
export function selectBalancedForkSeed(events: readonly SessionEvent[]): ForkSeedPlan {
  const openTurns = new Set<number>()
  let boundarySeq: number | undefined
  for (const event of events) {
    if (event.type === 'turn/start') openTurns.add(event.data.turn)
    else if (event.type === 'turn/end') {
      openTurns.delete(event.data.turn)
      if (openTurns.size === 0) boundarySeq = event.seq
    }
  }
  const boundary = boundarySeq
  if (boundary === undefined) return { seed: [], surfaceOrdinal: 0 }
  const seed = events.slice(0, boundary + 1)
  const surfaceOrdinal = events.reduce((count, event) => count + (isSurfaceEvent(event) && event.seq <= boundary ? 1 : 0), 0)
  return {
    boundarySeq: boundary,
    seed,
    surfaceOrdinal,
  }
}

/** Create a projection whose only mutable state is the supplied reader. */
export function createModelContextProjection(reader: SessionSurfaceReader): ModelContextProjection {
  return new ModelContextProjection(reader)
}

export class ModelContextProjection {
  constructor(private readonly reader: SessionSurfaceReader) {}

  snapshot(): ModelContextSnapshot {
    const nodes = stableNodes(this.reader)
    const boundary = latestCompletedStep(this.reader.events)
    const cursor: ParentContextCursor = {
      parentSessionId: this.reader.id,
      surfaceGeneration: this.reader.surface.replaceGeneration,
      stableSurfaceNodes: nodes.map(node => node.eventSeq),
      ...boundary === undefined ? {} : { stableStepBoundary: boundary },
    }
    return {
      parentSessionId: this.reader.id,
      surfaceGeneration: this.reader.surface.replaceGeneration,
      nodes,
      messages: nodes.flatMap(node => node.message === null ? [] : [node.message]),
      cursor,
      ...boundary === undefined ? {} : { stableStepBoundary: boundary },
      forkSeed: selectBalancedForkSeed(this.reader.events),
    }
  }

  deltaSince(cursor: ParentContextCursor): ModelContextDelta {
    if (cursor.parentSessionId !== this.reader.id) {
      throw new Error(`context cursor belongs to "${cursor.parentSessionId}", not "${this.reader.id}"`)
    }
    const next = this.snapshot()
    const previous = cursor.stableSurfaceNodes
    const current = next.cursor.stableSurfaceNodes
    const sameGeneration = cursor.surfaceGeneration === next.surfaceGeneration
    const isPrefix = previous.every((seq, index) => current[index] === seq)
    if (sameGeneration && isPrefix && current.length >= previous.length) {
      if (current.length === previous.length) return { kind: 'noop', cursor: next.cursor }
      return {
        kind: 'append',
        from: previous.length,
        segments: segmentsFor(next.nodes.slice(previous.length), next.parentSessionId, next.surfaceGeneration),
        cursor: next.cursor,
      }
    }

    let replaceFrom = 0
    while (replaceFrom < previous.length
      && replaceFrom < current.length
      && previous[replaceFrom] === current[replaceFrom]) replaceFrom += 1
    return {
      kind: 'replace',
      replaceFrom,
      segments: segmentsFor(next.nodes.slice(replaceFrom), next.parentSessionId, next.surfaceGeneration),
      cursor: next.cursor,
    }
  }

  planForkSeed(): ForkSeedPlan {
    return selectBalancedForkSeed(this.reader.events as readonly SessionEvent[])
  }

  /** Stable inherited segments that are not already owned by the fork seed. */
  inheritedAfterForkSeed(): InheritedContextSegment[] {
    const snapshot = this.snapshot()
    const seed = snapshot.forkSeed.boundarySeq ?? -1
    const nodes = snapshot.nodes.filter(node => node.eventSeq > seed)
    return segmentsFor(nodes, snapshot.parentSessionId, snapshot.surfaceGeneration)
  }
}

export function createAppendOnlyContextDelta(
  snapshot: ModelContextSnapshot,
  cursor: ParentContextCursor,
): ModelContextDelta {
  const current = snapshot.cursor.stableSurfaceNodes
  const previous = cursor.stableSurfaceNodes
  if (cursor.parentSessionId !== snapshot.parentSessionId) {
    throw new Error(`context cursor belongs to "${cursor.parentSessionId}", not "${snapshot.parentSessionId}"`)
  }
  const isPrefix = previous.every((seq, index) => current[index] === seq)
  if (cursor.surfaceGeneration === snapshot.surfaceGeneration && isPrefix) {
    if (previous.length === current.length) return { kind: 'noop', cursor: snapshot.cursor }
    return {
      kind: 'append',
      from: previous.length,
      segments: segmentsFor(snapshot.nodes.slice(previous.length), snapshot.parentSessionId, snapshot.surfaceGeneration),
      cursor: snapshot.cursor,
    }
  }
  return createCompactionReplacementDelta(snapshot, cursor)
}

export function createCompactionReplacementDelta(
  snapshot: ModelContextSnapshot,
  cursor: ParentContextCursor,
): Extract<ModelContextDelta, { kind: 'replace' }> {
  const current = snapshot.cursor.stableSurfaceNodes
  let replaceFrom = 0
  while (replaceFrom < cursor.stableSurfaceNodes.length
    && replaceFrom < current.length
    && cursor.stableSurfaceNodes[replaceFrom] === current[replaceFrom]) replaceFrom += 1
  return {
    kind: 'replace',
    replaceFrom,
    segments: segmentsFor(snapshot.nodes.slice(replaceFrom), snapshot.parentSessionId, snapshot.surfaceGeneration),
    cursor: snapshot.cursor,
  }
}

function stableNodes(reader: SessionSurfaceReader): ModelContextNode[] {
  const completed = completedSteps(reader.events)
  return reader.surface.nodes.map((eventSeq, ordinal) => {
    const raw = reader.events[eventSeq]
    const event = isSessionEvent(raw) ? raw : undefined
    const message = event === undefined ? null : reader.deriveEventMessage(event)
    const key = event === undefined ? undefined : stepKey(event.data)
    const stable = event === undefined
      ? false
      : event.type === 'user/message'
        || (key !== undefined && completed.has(key))
    return { ordinal, eventSeq, message, stable }
  }).filter(node => node.stable)
}

function segmentsFor(
  nodes: readonly ModelContextNode[],
  sourceSessionId: string,
  sourceGeneration: number,
): InheritedContextSegment[] {
  if (nodes.length === 0) return []
  const segments: InheritedContextSegment[] = []
  const first = nodes[0]
  if (first === undefined) return []
  let start = first.ordinal
  let messages: Message[] = []
  for (const [index, node] of nodes.entries()) {
    if (node.message !== null) messages.push(node.message)
    const last = index === nodes.length - 1
    const next = nodes[index + 1]
    if (!last && next !== undefined && node.ordinal + 1 === next.ordinal) continue
    segments.push({
      sourceSessionId,
      sourceGeneration,
      sourceSurfaceStart: start,
      sourceSurfaceEnd: node.ordinal + 1,
      messages,
    })
    start = node.ordinal + 1
    messages = []
  }
  return segments
}

function completedSteps(events: readonly unknown[]): Set<string> {
  const result = new Set<string>()
  for (const candidate of events) {
    if (!isSessionEvent(candidate) || candidate.type !== 'step/end') continue
    result.add(`${candidate.data.turn}:${candidate.data.step}`)
  }
  return result
}

function latestCompletedStep(events: readonly unknown[]): StableStepBoundary | undefined {
  let boundary: StableStepBoundary | undefined
  for (const candidate of events) {
    if (!isSessionEvent(candidate) || candidate.type !== 'step/end') continue
    const current = { turn: candidate.data.turn, step: candidate.data.step }
    if (boundary === undefined || current.turn > boundary.turn
      || (current.turn === boundary.turn && current.step > boundary.step)) boundary = current
  }
  return boundary
}

function stepKey(data: unknown): string | undefined {
  if (!isRecord(data) || typeof data.turn !== 'number' || typeof data.step !== 'number') return undefined
  return `${data.turn}:${data.step}`
}

function isSessionEvent(value: unknown): value is SessionEvent {
  return isRecord(value)
    && typeof value.type === 'string'
    && typeof value.seq === 'number'
    && typeof value.data === 'object'
    && value.data !== null
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

export default ModelContextProjection
