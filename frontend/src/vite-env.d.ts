/// <reference types="vite/client" />

/**
 * Typed environment variables.
 *
 * Vite only exposes variables prefixed with `VITE_` to client code — anything
 * else stays on the build machine, which is what keeps secrets out of the
 * bundle. Declaring them here means a typo is a compile error rather than an
 * `undefined` at runtime.
 */
interface ImportMetaEnv {
  /** Backend the dev-server proxy forwards to (build-time only). */
  readonly VITE_BACKEND_URL?: string
  /** Absolute REST base URL. Unset = same origin. */
  readonly VITE_API_BASE?: string
  /** Absolute WebSocket base URL. Unset = derived from the page origin. */
  readonly VITE_WS_BASE?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}
