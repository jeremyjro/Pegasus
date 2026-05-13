# Minimal static-page image for the farewell deployment of `cyrene`.
# Replaces the Next.js frontend with a single HTML response on port 3000.
FROM nginx:1.27-alpine

# Drop the default nginx config and replace with a tiny one that listens
# on 3000 (matches fly.toml's internal_port) and serves the farewell page
# for every path.
RUN rm /etc/nginx/conf.d/default.conf
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY index.html /usr/share/nginx/html/index.html

EXPOSE 3000
CMD ["nginx", "-g", "daemon off;"]
