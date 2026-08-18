import type { HostCordisInspectProviderRegistration } from '@deepseek-ai/dsh-cordis-host-runner'

interface CordisInspectRegistryLike {
  list(): readonly { platform: string; id: string }[]
  register(provider: HostCordisInspectProviderRegistration): () => void
}

interface CordisInspectContextLike {
  cordisInspect: CordisInspectRegistryLike
}

/**
 * Register one static Host inspect provider across preset generations.
 *
 * The registry is process-global, while a preset's plugin fiber is scoped to
 * one session. Keeping an existing provider is therefore the correct result
 * during resume/HMR; the registry owns its eventual disposal.
 */
export function registerHostInspectProvider(
  ctx: CordisInspectContextLike,
  provider: HostCordisInspectProviderRegistration,
): () => void {
  if (ctx.cordisInspect.list().some(entry => entry.platform === 'host' && entry.id === provider.manifest.id)) {
    return () => {}
  }
  try {
    return ctx.cordisInspect.register(provider)
  } catch (error: unknown) {
    // Two preset generations can pass the presence check concurrently. Treat
    // that exact race as the same idempotent case; unrelated setup failures
    // must still reject the preset mount.
    if (error instanceof Error && error.message === `Host Cordis inspect provider "${provider.manifest.id}" is already registered`) {
      return () => {}
    }
    throw error
  }
}
