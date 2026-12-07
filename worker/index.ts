interface Env {
  ASSETS: {
    fetch(request: Request): Promise<Response>;
  };
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    try {
      if (url.pathname === '/api/health') {
        console.log(
          JSON.stringify({
            message: 'health check',
            method: request.method,
            path: url.pathname,
          })
        );
        return Response.json(
          {
            status: 'ok',
            app: 'CatTalk AI',
            mode: 'local-first-pwa',
            timestamp: new Date().toISOString(),
          },
          {
            headers: {
              'Cache-Control': 'no-store',
              'X-Content-Type-Options': 'nosniff',
            },
          }
        );
      }

      return await env.ASSETS.fetch(request);
    } catch (error) {
      const msg = error instanceof Error ? error.message : 'Unknown error';
      console.error(
        JSON.stringify({
          message: 'worker request error',
          path: url.pathname,
          error: msg,
        })
      );
      return Response.json({ error: 'Internal server error' }, { status: 500 });
    }
  },
};
