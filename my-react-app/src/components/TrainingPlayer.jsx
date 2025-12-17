import React, { useState, useEffect, useCallback } from 'react';
import ReactFlow, { 
  useNodesState, 
  useEdgesState, 
  Controls, 
  Background, 
  ReactFlowProvider,
  useReactFlow,
  MiniMap,
}  from 'reactflow';

import dagre from 'dagre';
import 'reactflow/dist/style.css';
import {
  Box,
  Paper,
  Typography,
  IconButton,
  Slider,
  Chip,
  LinearProgress,
  Card,
  CardContent,
  Tooltip,
} from '@mui/material';
import {
  PlayArrow as PlayIcon,
  Pause as PauseIcon,
  SkipNext as NextIcon,
  SkipPrevious as PrevIcon,
  RestartAlt as RestartIcon,
  Speed as SpeedIcon,
} from '@mui/icons-material';
import { formatEventData } from '../utils/formatters';

const nodeTypes = {};

const styles = {
  container: {
    position: 'relative',
    width: '100%',
    height: '600px',
    border: '1px solid',
    borderColor: 'divider',
    borderRadius: 2,
    overflow: 'hidden',
  },
  controls: {
    position: 'absolute',
    bottom: 16,
    left: '50%',
    transform: 'translateX(-50%)',
    display: 'flex',
    alignItems: 'center',
    gap: 2,
    backgroundColor: 'rgba(255, 255, 255, 0.9)',
    backdropFilter: 'blur(8px)',
    padding: '12px 20px',
    borderRadius: 3,
    boxShadow: '0 4px 12px rgba(0, 0, 0, 0.1)',
    zIndex: 10,
    border: '1px solid',
    borderColor: 'divider',
  },
  infoPanel: {
    position: 'absolute',
    top: 16,
    right: 16,
    width: 300,
    backgroundColor: 'rgba(255, 255, 255, 0.9)',
    backdropFilter: 'blur(8px)',
    borderRadius: 2,
    boxShadow: '0 4px 12px rgba(0, 0, 0, 0.1)',
    zIndex: 10,
    border: '1px solid',
    borderColor: 'divider',
    overflow: 'hidden',
  },
  speedControl: {
    position: 'absolute',
    top: 16,
    left: 16,
    backgroundColor: 'rgba(255, 255, 255, 0.9)',
    backdropFilter: 'blur(8px)',
    borderRadius: 2,
    padding: 1,
    zIndex: 10,
    border: '1px solid',
    borderColor: 'divider',
  },
};

const getLayout = (nodes, edges) => {
  const dagreGraph = new dagre.graphlib.Graph();
  dagreGraph.setDefaultEdgeLabel(() => ({}));
  dagreGraph.setGraph({ 
    rankdir: 'TB',
    nodesep: 100,
    ranksep: 100,
  });

  nodes.forEach((node) => {
    dagreGraph.setNode(node.id, { width: 250, height: 100 });
  });

  edges.forEach((edge) => {
    dagreGraph.setEdge(edge.source, edge.target);
  });

  dagre.layout(dagreGraph);

  return nodes.map((node) => {
    const pos = dagreGraph.node(node.id);
    return {
      ...node,
      position: { 
        x: pos ? pos.x - 125 : 0, 
        y: pos ? pos.y - 50 : 0 
      },
    };
  });
};

const TrainingPlayerInner = ({ history }) => {
  const [nodes, setNodes, onNodesChange] = useEdgesState([]);
  const [edges, setEdges, onEdgesChange] = useNodesState([]);
  const [currentStep, setCurrentStep] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [nodeMap, setNodeMap] = useState({});
  
  const { fitView } = useReactFlow();

  const renderStep = useCallback((stepIndex) => {
    if (!history || history.length === 0) return;

    let tempNodes = [];
    let tempEdges = [];
    const nodesMap = {};

    for (let i = 0; i <= stepIndex; i++) {
      const event = history[i];
      
      if (!event) continue;

      if (event.type === 'NODE_INIT' && event.node_id) {
        const nodeId = event.node_id;
        
        nodesMap[nodeId] = {
          ...nodesMap[nodeId],
          id: nodeId,
          type: 'default',
          data: {
            label: (
              <Box sx={{ p: 1 }}>
                <Typography variant="caption" color="text.secondary">
                  Node {nodeId}
                </Typography>
                <Typography variant="body2">
                  {event.data?.samples || 0} samples
                </Typography>
              </Box>
            ),
            status: 'initialized',
            samples: event.data?.samples,
          },
          style: {
            border: '2px solid #6b7280',
            borderRadius: 8,
            padding: 4,
            backgroundColor: 'white',
            width: 250,
          },
        };

        if (event.data?.parent_id && nodesMap[event.data.parent_id]) {
          tempEdges.push({
            id: `e-${event.data.parent_id}-${nodeId}`,
            source: event.data.parent_id,
            target: nodeId,
            type: 'smoothstep',
            animated: true,
            style: { strokeWidth: 2 },
          });
        }
      }
      else if (event.type === 'PILOT_RUN' && event.node_id && nodesMap[event.node_id]) {
        nodesMap[event.node_id] = {
          ...nodesMap[event.node_id],
          data: {
            ...nodesMap[event.node_id].data,
            status: 'pilot_run',
            pilot_data: event.data?.pilot_data || [],
          },
          style: {
            ...nodesMap[event.node_id].style,
            border: '2px solid #8b5cf6',
            boxShadow: '0 0 20px rgba(139, 92, 246, 0.3)',
          },
        };
      }
      else if (event.type === 'MUTE_VARS' && event.node_id && nodesMap[event.node_id]) {
        nodesMap[event.node_id] = {
          ...nodesMap[event.node_id],
          data: {
            ...nodesMap[event.node_id].data,
            status: 'muted',
            muted_vars: event.data?.muted_vars || [],
          },
          style: {
            ...nodesMap[event.node_id].style,
            border: '2px solid #ef4444',
          },
        };
      }
      else if (event.type === 'SPLIT_DECISION' && event.node_id && nodesMap[event.node_id]) {
        nodesMap[event.node_id] = {
          ...nodesMap[event.node_id],
          data: {
            ...nodesMap[event.node_id].data,
            status: 'split',
            split_description: event.data?.split_description,
            split_gain: event.data?.split_gain,
          },
          style: {
            ...nodesMap[event.node_id].style,
            border: '2px solid #3b82f6',
          },
        };
      }
      else if (event.type === 'MAKE_LEAF' && event.node_id && nodesMap[event.node_id]) {
        nodesMap[event.node_id] = {
          ...nodesMap[event.node_id],
          data: {
            ...nodesMap[event.node_id].data,
            status: 'leaf',
            prediction: event.data?.prediction,
          },
          style: {
            ...nodesMap[event.node_id].style,
            border: '2px solid #10b981',
            backgroundColor: 'rgba(16, 185, 129, 0.05)',
          },
        };
      }
    }

    // Convert map to array
    tempNodes = Object.values(nodesMap);

    // Apply layout
    if (tempNodes.length > 0) {
      const layoutedNodes = getLayout(tempNodes, tempEdges);
      setNodes(layoutedNodes);
      setEdges(tempEdges);
      setNodeMap(nodesMap);

      // Fit view
      setTimeout(() => {
        fitView({ duration: 500, padding: 0.2 });
      }, 0);
    }

  }, [history, setNodes, setEdges, fitView]);

  useEffect(() => {
    if (history && history.length > 0) {
      renderStep(currentStep);
    }
  }, [currentStep, renderStep, history]);

  useEffect(() => {
    let interval;
    if (isPlaying && currentStep < history.length - 1) {
      interval = setInterval(() => {
        setCurrentStep(prev => prev + 1);
      }, 1000 / speed); // Vitesse ajustable
    } else if (currentStep >= history.length - 1) {
      setIsPlaying(false);
    }
    return () => clearInterval(interval);
  }, [isPlaying, currentStep, history?.length, speed]);

  const handleSpeedChange = (newSpeed) => {
    setSpeed(newSpeed);
  };

  const currentEvent = history?.[currentStep] || {};

  if (!history || history.length === 0) {
    return (
      <Paper sx={styles.container}>
        <Box
          sx={{
            display: 'flex',
            flexDirection: 'column',
            justifyContent: 'center',
            alignItems: 'center',
            height: '100%',
            gap: 2,
          }}
        >
          <Typography variant="h6" color="text.secondary">
            No training history available
          </Typography>
          <Typography variant="body2" color="text.secondary">
            The model was trained without history capture or history is empty.
          </Typography>
        </Box>
      </Paper>
    );
  }

  const eventInfo = formatEventData(currentEvent);

  return (
    <Box sx={styles.container}>
      {/* Speed Control */}
      <Paper sx={styles.speedControl}>
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.5 }}>
          <SpeedIcon fontSize="small" color="action" />
          <Slider
            size="small"
            value={speed}
            onChange={(e, val) => handleSpeedChange(val)}
            min={0.5}
            max={5}
            step={0.5}
            sx={{ width: 100 }}
            marks={[
              { value: 0.5, label: '0.5x' },
              { value: 2.5, label: '2.5x' },
              { value: 5, label: '5x' },
            ]}
          />
        </Box>
      </Paper>

      {/* Info Panel */}
      <Paper sx={styles.infoPanel}>
        <Box sx={{ p: 2, borderBottom: '1px solid', borderColor: 'divider' }}>
          <Typography variant="subtitle1" fontWeight={600}>
            Training Progress
          </Typography>
          <LinearProgress 
            variant="determinate" 
            value={(currentStep / (history.length - 1)) * 100}
            sx={{ mt: 1 }}
          />
          <Typography variant="caption" color="text.secondary" sx={{ mt: 0.5, display: 'block' }}>
            Step {currentStep + 1} of {history.length}
          </Typography>
        </Box>

        <Box sx={{ p: 2 }}>
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 2 }}>
            <Box
              sx={{
                width: 40,
                height: 40,
                borderRadius: 2,
                backgroundColor: eventInfo.color + '20',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                fontSize: 20,
              }}
            >
              {eventInfo.icon}
            </Box>
            <Box>
              <Typography variant="subtitle2" fontWeight={600}>
                {eventInfo.title}
              </Typography>
              <Typography variant="caption" color="text.secondary">
                {eventInfo.description}
              </Typography>
            </Box>
          </Box>

          {currentEvent.data && (
            <Card variant="outlined">
              <CardContent sx={{ p: 1.5 }}>
                <Typography variant="caption" color="text.secondary" display="block" gutterBottom>
                  Event Details
                </Typography>
                {Object.entries(currentEvent.data).map(([key, value]) => (
                  <Box key={key} sx={{ display: 'flex', justifyContent: 'space-between', mb: 0.5 }}>
                    <Typography variant="caption" color="text.secondary">
                      {key.replace(/_/g, ' ')}:
                    </Typography>
                    <Typography variant="caption" fontWeight={500}>
                      {typeof value === 'object' ? JSON.stringify(value) : String(value)}
                    </Typography>
                  </Box>
                ))}
              </CardContent>
            </Card>
          )}
        </Box>
      </Paper>

      {/* Controls */}
      <Paper sx={styles.controls}>
        <Tooltip title="Restart">
          <IconButton 
            onClick={() => setCurrentStep(0)}
            disabled={currentStep === 0}
            size="small"
          >
            <RestartIcon />
          </IconButton>
        </Tooltip>

        <Tooltip title="Previous">
          <IconButton 
            onClick={() => setCurrentStep(prev => Math.max(0, prev - 1))}
            disabled={currentStep === 0}
            size="small"
          >
            <PrevIcon />
          </IconButton>
        </Tooltip>

        <Tooltip title={isPlaying ? "Pause" : "Play"}>
          <IconButton 
            onClick={() => setIsPlaying(!isPlaying)}
            color={isPlaying ? "primary" : "default"}
            size="small"
          >
            {isPlaying ? <PauseIcon /> : <PlayIcon />}
          </IconButton>
        </Tooltip>

        <Tooltip title="Next">
          <IconButton 
            onClick={() => setCurrentStep(prev => Math.min(history.length - 1, prev + 1))}
            disabled={currentStep === history.length - 1}
            size="small"
          >
            <NextIcon />
          </IconButton>
        </Tooltip>

        <Slider
          value={currentStep}
          onChange={(e, val) => {
            setIsPlaying(false);
            setCurrentStep(val);
          }}
          min={0}
          max={history.length - 1}
          sx={{ width: 200, mx: 2 }}
        />
      </Paper>

      {/* React Flow Graph */}
      <ReactFlow
        nodes={nodes}
        edges={edges}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        nodesDraggable={false}
        nodesConnectable={false}
        elementsSelectable={true}
        fitView
        attributionPosition="bottom-right"
      >
        <Background color="#f1f5f9" gap={16} />
        <Controls showInteractive={false} />
        <MiniMap 
          nodeStrokeColor={(n) => {
            if (n.data?.status === 'leaf') return '#10b981';
            if (n.data?.status === 'split') return '#3b82f6';
            if (n.data?.status === 'pilot_run') return '#8b5cf6';
            if (n.data?.status === 'muted') return '#ef4444';
            return '#6b7280';
          }}
          nodeColor={(n) => {
            if (n.data?.status === 'leaf') return '#d1fae5';
            return 'white';
          }}
          maskColor="rgba(255, 255, 255, 0.6)"
        />
      </ReactFlow>
    </Box>
  );
};

const TrainingPlayer = (props) => {
  return (
    <ReactFlowProvider>
      <TrainingPlayerInner {...props} />
    </ReactFlowProvider>
  );
};

export default TrainingPlayer;