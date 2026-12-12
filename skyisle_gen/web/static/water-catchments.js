'use strict';

// 三角面的三个源顶点各拥有水平面积的三分之一。只在跨分水岭的面上，
// 用边中点和重心沿原床面切出三个角区，让着色、点击和源面积使用同一条边界。
function buildCatchmentTerrain(xyz, owners, triangles, chunks, regions, sourceNormals = null) {
  const count=regions.length;
  const neighbors = Array.from({length: count + 1}, () => new Set());
  const bounds = Array.from({length: count + 1}, () => [
    [Infinity, Infinity, Infinity], [-Infinity, -Infinity, -Infinity]
  ]);
  let divided = 0;
  for (let i = 0; i < triangles.length; i += 3) {
    const a = owners[triangles[i]], b = owners[triangles[i+1]], c = owners[triangles[i+2]];
    if (a === b && b === c) continue;
    divided++;
    for (const [u,v] of [[a,b],[b,c],[c,a]]) {
      if (u !== v) { neighbors[u].add(v); neighbors[v].add(u); }
    }
  }
  // 相邻分区优先取不同的地形色，固定从大流域往小流域分配。
  const palette = new Int8Array(count + 1).fill(-1);
  for (let id = 1; id <= count; id++) {
    if (!regions[id-1].channel_rank) continue;
    let used = 0;
    for (const adjacent of neighbors[id]) if (palette[adjacent] >= 0) used |= 1 << palette[adjacent];
    for (let j = 0; j < 8; j++) {
      palette[id] = (regions[id-1].channel_rank - 1 + j) % 8;
      if (!(used & (1 << palette[id]))) break;
    }
  }
  const n = owners.length;
  const points = divided ? new Float32Array(xyz.length + 27 * divided) : xyz;
  if (divided) points.set(xyz);
  const normals = sourceNormals && divided ? new Int8Array(points.length) : sourceNormals;
  if (sourceNormals && divided) normals.set(sourceNormals);
  const tags = new Uint32Array(n + 9 * divided);
  function register(vertex, id) {
    if (!id || id > count) throw Error('床面顶点缺少有效流域编号');
    tags[vertex] = id * 8 + Math.max(0, palette[id]);
    const [low, high] = bounds[id];
    for (let k = 0; k < 3; k++) {
      const value = points[3*vertex+k];
      low[k] = Math.min(low[k], value);
      high[k] = Math.max(high[k], value);
    }
  }
  for (let i = 0; i < n; i++) register(i, owners[i]);
  const indices = new Uint32Array(triangles.length + 15 * divided), ranges = new Map();
  let next = n, written = 0;
  for (const tile of chunks) {
    const [first,length] = tile.land, begin = written;
    for (let i = first; i < first + length; i += 3) {
      const a = triangles[i], b = triangles[i+1], c = triangles[i+2];
      if (owners[a] === owners[b] && owners[a] === owners[c]) {
        indices[written++] = a; indices[written++] = b; indices[written++] = c;
        continue;
      }
      const vertices = [a,b,c];
      for (let corner = 0; corner < 3; corner++) {
        const u = vertices[corner], v = vertices[(corner+1)%3], w = vertices[(corner+2)%3];
        for (let k = 0; k < 3; k++) {
          const x = xyz[u*3+k], y = xyz[v*3+k], z = xyz[w*3+k];
          points[next*3+k] = (x+y)/2;
          points[(next+1)*3+k] = (xyz[a*3+k]+xyz[b*3+k]+xyz[c*3+k])/3;
          points[(next+2)*3+k] = (x+z)/2;
          // 分区新顶点按原三角形的重心权重插值，片元统一归一化。
          if (normals) {
            const nu = normals[u*3+k], nv = normals[v*3+k], nw = normals[w*3+k];
            normals[next*3+k] = Math.round((nu+nv)/2);
            normals[(next+1)*3+k] = Math.round((nu+nv+nw)/3);
            normals[(next+2)*3+k] = Math.round((nu+nw)/2);
          }
        }
        for (let j = 0; j < 3; j++) register(next+j, owners[u]);
        indices.set([u,next,next+1,u,next+1,next+2], written);
        written += 6; next += 3;
      }
    }
    ranges.set(first, [begin, written-begin]);
  }
  // 标签落在本流域的实测点上。凹形分区的包围盒中心可能在邻域。
  const labelVertices = new Uint32Array(count + 1);
  const distance = new Float64Array(count + 1).fill(Infinity);
  for (let i=0;i<n;i++) {
    const id=owners[i], [low,high]=bounds[id];
    const dx=xyz[3*i]-(low[0]+high[0])/2, dz=xyz[3*i+2]-(low[2]+high[2])/2;
    const squared=dx*dx+dz*dz;
    if (squared<distance[id]) {distance[id]=squared; labelVertices[id]=i;}
  }
  return {points, normals, tags, indices, ranges, bounds, labelVertices};
}
