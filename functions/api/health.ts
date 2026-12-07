export const onRequestGet: PagesFunction = async () => {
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
};
